// Optional profiling library for the board's OpenCV 4.2.0 ABI. Records only slow half-size builds.
#include <opencv2/opencv.hpp>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <typeinfo>
#ifdef NPS_GMC_STACKS
#include "gmc_stack.hpp"
#endif
#ifdef NPS_GMC_POOL
#ifdef NPS_GMC_SHARED_QUEUE
#include "gmc_chunk_queue.hpp"
#else
#include "fixed_gmc.hpp"
#endif
#endif

namespace {
long long stamp(clockid_t which) {
    timespec t{};
    clock_gettime(which,&t);
    return static_cast<long long>(t.tv_sec)*1000000000+t.tv_nsec;
}
template<class Fn> Fn original(const char* name) {
    void* ptr=dlsym(RTLD_NEXT,name);
    if(!ptr) {std::fprintf(stderr,"OpenCV instrumentation symbol missing: %s\n",name);std::abort();}
    return reinterpret_cast<Fn>(ptr);
}
struct Span {
    const char* operation;
    int rows;
    long long start,us_cpu,end;
    long voluntary=0,involuntary=0;
    std::atomic<long long> body_cpu{0},owner_body_cpu{0},max_body_wall{0};
    std::atomic<long long> first_body_start{0},last_body_end{0};
    std::atomic<int> body_calls{0};
};
struct Trace {Span spans[48];int size;bool nested;};
thread_local Trace* active_pyramid_trace=nullptr;
thread_local int serial_rows=0;
thread_local int serial_calls=0;
thread_local bool serial_pyramid=false;
thread_local bool in_pyrdown=false;
thread_local bool gray_trace_active=false;
thread_local int resize_scope=0;
std::atomic<unsigned long> serial_resize_calls[2]{};
bool body_stats() {
    static const bool enabled=std::getenv("NPS_PYR_BODY_STATS")!=nullptr;
    return enabled;
}
struct Step {
    Span* s=nullptr;
    Step(const char* op,int rows) {
        if(!active_pyramid_trace || active_pyramid_trace->nested || active_pyramid_trace->size>=48) return;
        s=&active_pyramid_trace->spans[active_pyramid_trace->size++];
        active_pyramid_trace->nested=true;
        s->operation=op;s->rows=rows;
        if(body_stats()) {
            rusage usage{};
            getrusage(RUSAGE_THREAD,&usage);
            s->voluntary=usage.ru_nvcsw;s->involuntary=usage.ru_nivcsw;
        }
        s->us_cpu=stamp(CLOCK_THREAD_CPUTIME_ID);s->start=stamp(CLOCK_MONOTONIC);
    }
    ~Step() {
        if(!s) return;
        s->end=stamp(CLOCK_MONOTONIC);
        s->us_cpu=stamp(CLOCK_THREAD_CPUTIME_ID)-s->us_cpu;
        if(body_stats()) {
            rusage usage{};
            getrusage(RUSAGE_THREAD,&usage);
            s->voluntary=usage.ru_nvcsw-s->voluntary;s->involuntary=usage.ru_nivcsw-s->involuntary;
        }
        active_pyramid_trace->nested=false;
    }
};
int trace_fd(const char* variable) {
    const char* path=std::getenv(variable);
    return path ? open(path,O_CREAT|O_APPEND|O_WRONLY|O_CLOEXEC,0644) : -1;
}
void emit(const Trace& t,long long start,long long end,bool motion=false) {
    static const int pyramid_fd=trace_fd("NPS_PYR_SPANS");
    static const int motion_fd=trace_fd("NPS_MOTION_PAR_SPANS");
    const int fd=motion ? motion_fd : pyramid_fd;
    if(fd<0) return;
    char buf[8192];
    size_t n=0;
    for(int i=0;i<t.size;++i) {
        const Span& s=t.spans[i];
        int len;
        if(body_stats()) {
            len=std::snprintf(buf+n,sizeof(buf)-n,"%lld,%lld,%d,%s,%d,%lld,%lld,%lld,%ld,%ld,%d,%lld,%lld,%lld,%lld,%lld\n",
                start,end,i,s.operation,s.rows,s.start,s.end,s.us_cpu,s.voluntary,s.involuntary,
                s.body_calls.load(),s.body_cpu.load(),s.owner_body_cpu.load(),s.max_body_wall.load(),
                s.first_body_start.load(),s.last_body_end.load());
        } else {
            len=std::snprintf(buf+n,sizeof(buf)-n,"%lld,%lld,%d,%s,%d,%lld,%lld,%lld\n",
                start,end,i,s.operation,s.rows,s.start,s.end,s.us_cpu);
        }
        if(len<0 || static_cast<size_t>(len)>=sizeof(buf)-n) std::abort();
        n+=len;
    }
    if(write(fd,buf,n)!=ssize_t(n)) std::abort();
}

class TimedBody final : public cv::ParallelLoopBody {
public:
    TimedBody(const cv::ParallelLoopBody& base,Span& span):base_(base),span_(span),owner_(pthread_self()) {}
    void operator()(const cv::Range& range) const override {
        const auto start=stamp(CLOCK_MONOTONIC);
        const auto cpu=stamp(CLOCK_THREAD_CPUTIME_ID);
        base_(range);
        const auto elapsed_cpu=stamp(CLOCK_THREAD_CPUTIME_ID)-cpu;
        const auto end=stamp(CLOCK_MONOTONIC);
        const auto wall=end-start;
        span_.body_calls.fetch_add(1,std::memory_order_relaxed);
        span_.body_cpu.fetch_add(elapsed_cpu,std::memory_order_relaxed);
        if(pthread_equal(owner_,pthread_self())) span_.owner_body_cpu.fetch_add(elapsed_cpu,std::memory_order_relaxed);
        auto longest=span_.max_body_wall.load(std::memory_order_relaxed);
        while(longest<wall && !span_.max_body_wall.compare_exchange_weak(longest,wall,std::memory_order_relaxed)) {}
        auto earliest=span_.first_body_start.load(std::memory_order_relaxed);
        while((!earliest || earliest>start) &&
              !span_.first_body_start.compare_exchange_weak(earliest,start,std::memory_order_relaxed)) {}
        auto latest=span_.last_body_end.load(std::memory_order_relaxed);
        while(latest<end && !span_.last_body_end.compare_exchange_weak(latest,end,std::memory_order_relaxed)) {}
    }
private:
    const cv::ParallelLoopBody& base_;
    Span& span_;
    pthread_t owner_;
};

template<class Operation>
void gray_operation(const char* name,int rows,Operation&& operate) {
    static const int fd=trace_fd("NPS_GRAY_TRACE");
    if(fd<0 || active_pyramid_trace) { operate(); return; }
    Trace local{};
    active_pyramid_trace=&local;
    gray_trace_active=true;
    const auto tid=syscall(SYS_gettid);
    const int cpu_start=sched_getcpu();
#ifdef NPS_GMC_STACKS
    static const int stack_fd=trace_fd("NPS_GMC_STACK");
    GmcStackSampler* sampling=nullptr;
    if(stack_fd>=0) {
        thread_local GmcStackSampler sampler;
        if(sampler.begin()) sampling=&sampler;
        else if(sampler.error()) {
            static std::atomic<bool> reported{false};
            if(!reported.exchange(true)) std::fprintf(stderr,"GMC stack sampling failed: %s\n",std::strerror(sampler.error()));
        }
    }
#endif
    try {
        Step span(name,rows);
        operate();
    } catch(...) {
#ifdef NPS_GMC_STACKS
        if(sampling) sampling->end(stack_fd,name,0,0);
#endif
        gray_trace_active=false;
        active_pyramid_trace=nullptr;
        throw;
    }
    gray_trace_active=false;
    active_pyramid_trace=nullptr;
    const auto& s=local.spans[0];
#ifdef NPS_GMC_STACKS
    if(sampling) sampling->end(stack_fd,name,s.start,s.end);
#endif
    thread_local unsigned samples=0;
    if(s.end-s.start<4000000 && (++samples%63)!=1) return;
    char row[600];
    const int length=std::snprintf(row,sizeof(row),
        "%s,%ld,%d,%d,%lld,%lld,%lld,%ld,%ld,%d,%lld,%lld,%lld,%lld,%lld\n",
        name,tid,cpu_start,sched_getcpu(),s.start,s.end,s.us_cpu,s.voluntary,s.involuntary,
        s.body_calls.load(),s.body_cpu.load(),s.owner_body_cpu.load(),s.max_body_wall.load(),
        s.first_body_start.load(),s.last_body_end.load());
    if(length<=0 || length>=int(sizeof(row)) || write(fd,row,length)!=length)
        std::abort();
}
}

extern "C" int nps_motion_resize_scope(int kind) noexcept {
    const int previous=resize_scope;
    resize_scope=kind;
    return previous;
}

extern "C" unsigned long nps_serial_resize_calls(int kind) noexcept {
    return serial_resize_calls[kind-1].load(std::memory_order_relaxed);
}

namespace cv {
void cvtColor(InputArray src,OutputArray dst,int code,int dst_channels) {
    static const auto call=original<decltype(&cvtColor)>(
        "_ZN2cv8cvtColorERKNS_11_InputArrayERKNS_12_OutputArrayEii");
    static const bool enabled=std::getenv("NPS_GRAY_TRACE")!=nullptr;
    if(enabled && code==COLOR_RGB2GRAY && (src.cols()==1920 || src.cols()==1280))
        gray_operation("RGB2GRAY",src.rows(),[&] { call(src,dst,code,dst_channels); });
    else
        call(src,dst,code,dst_channels);
}

void resize(InputArray src,OutputArray dst,Size size,double fx,double fy,int mode) {
    static const auto call=original<decltype(&resize)>(
        "_ZN2cv6resizeERKNS_11_InputArrayERKNS_12_OutputArrayENS_5Size_IiEEddi");
    static const bool enabled=std::getenv("NPS_GRAY_TRACE")!=nullptr;
    const bool sampled_half=src.type()==CV_8UC1 && (src.cols()==1920 || src.cols()==1280) &&
        size.width==src.cols()/2 && size.height==src.rows()/2;
    if(enabled && (resize_scope || sampled_half))
        gray_operation(resize_scope==2 ? "ResidualResize" : "GrayResizeHalf",src.rows(),
                       [&] { call(src,dst,size,fx,fy,mode); });
    else
        call(src,dst,size,fx,fy,mode);
}

#ifdef NPS_GMC_STACKS
void GaussianBlur(InputArray src,OutputArray dst,Size size,double sigma_x,double sigma_y,int border) {
    static const auto call=original<decltype(&GaussianBlur)>(
        "_ZN2cv12GaussianBlurERKNS_11_InputArrayERKNS_12_OutputArrayENS_5Size_IiEEddi");
    static const bool enabled=std::getenv("NPS_GMC_STACK")!=nullptr;
    if(enabled && src.type()==CV_8UC1 && (src.cols()==1920 || src.cols()==1280) && size==Size(5,5))
        gray_operation("ResidualBlur",src.rows(),[&] {call(src,dst,size,sigma_x,sigma_y,border);});
    else
        call(src,dst,size,sigma_x,sigma_y,border);
}
#endif

int buildOpticalFlowPyramid(InputArray image,OutputArrayOfArrays pyr,Size win,int levels,bool deriv,int border,int dborder,bool reuse) {
    static const auto call=original<decltype(&buildOpticalFlowPyramid)>(
        "_ZN2cv23buildOpticalFlowPyramidERKNS_11_InputArrayERKNS_12_OutputArrayENS_5Size_IiEEibiib");
    static const bool capture=std::getenv("NPS_PYR_SPANS")!=nullptr;
    static const bool capture_all=std::getenv("NPS_PYR_SPANS_ALL")!=nullptr;
    static const bool serial=std::getenv("NPS_PYR_BASE_SERIAL")!=nullptr;
    static const bool serial_all=std::getenv("NPS_PYR_BUILD_SERIAL")!=nullptr;
    const bool select=serial && reuse && image.getMat().isSubmatrix();
    int width=image.cols();
    if((!capture && !select && !serial_all) || serial_pyramid || serial_rows || active_pyramid_trace ||
       (width!=960 && width!=640) || levels!=3 || !deriv)
        return call(image,pyr,win,levels,deriv,border,dborder,reuse);
    if(select) { serial_rows=image.rows();serial_calls=0; }
    serial_pyramid=serial_all;
    Trace local{};
    active_pyramid_trace=capture ? &local : nullptr;
    const auto start=capture ? stamp(CLOCK_MONOTONIC) : 0;
    int result;
    try { result=call(image,pyr,win,levels,deriv,border,dborder,reuse); }
    catch(...) {active_pyramid_trace=nullptr;serial_rows=0;serial_pyramid=false;throw;}
    const auto end=capture ? stamp(CLOCK_MONOTONIC) : 0;
    active_pyramid_trace=nullptr;
    serial_rows=0;
    serial_pyramid=false;
    if(select && serial_calls!=1) throw std::runtime_error("unexpected OpenCV base derivative call count");
    if(capture && (capture_all || end-start>=4000000)) emit(local,start,end);
    return result;
}
void parallel_for_(const Range& r,const ParallelLoopBody& body,double stripes) {
    using Fn=void(*)(const Range&,const ParallelLoopBody&,double);
    static const auto call=original<Fn>("_ZN2cv13parallel_for_ERKNS_5RangeERKNS_16ParallelLoopBodyEd");
    static const bool motion_probe=std::getenv("NPS_MOTION_PAR_SPANS")!=nullptr;
    static const bool serial_resize=std::getenv("NPS_LOCAL_SERIAL_RESIZE")!=nullptr;
    if(serial_resize && resize_scope) {
        serial_resize_calls[resize_scope-1].fetch_add(1,std::memory_order_relaxed);
        if(gray_trace_active && active_pyramid_trace && body_stats()) {
            const TimedBody timed(body,active_pyramid_trace->spans[0]);
            timed(r);
        } else {
            body(r);
        }
        return;
    }
    const char* tag=typeid(body).name();
#ifdef NPS_GMC_POOL
    static const bool fixed_gmc=std::getenv("NPS_GMC_FIXED_STRIPES")!=nullptr;
    const bool fixed_lk=fixed_gmc && std::strcmp(tag,"N2cv6detail16LKTrackerInvokerE")==0;
    const bool fixed_affine=fixed_gmc && fixed_affine_scope &&
        std::strcmp(tag,"N2cv29ParallelLoopBodyLambdaWrapperE")==0;
    if(fixed_lk || fixed_affine) {
        static FixedGmcWorkers workers;
        (fixed_lk ? fixed_lk_calls : fixed_affine_calls).fetch_add(1,std::memory_order_relaxed);
        workers.run(r,body);
        return;
    }
#endif
    if(motion_probe && !active_pyramid_trace && !serial_pyramid &&
       (std::strstr(tag,"LKTrackerInvoker") ||
        (std::strstr(tag,"ParallelLoopBodyLambdaWrapper") && (r.size()==1080 || r.size()==960)))) {
        Trace local{};
        active_pyramid_trace=&local;
        const auto start=stamp(CLOCK_MONOTONIC);
        try {
            Step step(tag,r.size());
            const TimedBody timed(body,*step.s);
            call(r,timed,stripes);
        } catch(...) {
            active_pyramid_trace=nullptr;
            throw;
        }
        const auto end=stamp(CLOCK_MONOTONIC);
        active_pyramid_trace=nullptr;
        thread_local unsigned probes=0;
        if(end-start>=5000000 || (++probes%63)==1) emit(local,start,end,true);
        return;
    }
    Span* parent=nullptr;
    if(body_stats() && active_pyramid_trace && active_pyramid_trace->nested && active_pyramid_trace->size>0) {
        auto& last=active_pyramid_trace->spans[active_pyramid_trace->size-1];
        if(gray_trace_active || std::strcmp(last.operation,"pyrDown")==0) parent=&last;
    }
    Step s(active_pyramid_trace && !active_pyramid_trace->nested ? tag : "parallel",r.size());
    if(serial_pyramid && (in_pyrdown ||
       std::strcmp(tag,"N2cv6detail17SharrDerivInvokerE")==0)) {
        if((s.s || parent) && body_stats()) {
            const TimedBody timed(body,*(s.s ? s.s : parent));
            timed(r);
        } else {
            body(r);
        }
        return;
    }
    if(serial_rows && r.start==0 && r.size()==serial_rows &&
       std::strcmp(tag,"N2cv6detail17SharrDerivInvokerE")==0) {
        ++serial_calls;
        body(r);
        return;
    }
    if((s.s || parent) && body_stats()) {
        const TimedBody timed(body,*(s.s ? s.s : parent));
        call(r,timed,stripes);
    } else {
        call(r,body,stripes);
    }
}
void copyMakeBorder(InputArray src,OutputArray dst,int top,int bottom,int left,int right,int mode,const Scalar& value) {
    static const auto call=original<decltype(&copyMakeBorder)>(
        "_ZN2cv14copyMakeBorderERKNS_11_InputArrayERKNS_12_OutputArrayEiiiiiRKNS_7Scalar_IdEE");
    Step s("copyMakeBorder",active_pyramid_trace && !active_pyramid_trace->nested ? src.rows() : 0);
    call(src,dst,top,bottom,left,right,mode,value);
}
void pyrDown(InputArray src,OutputArray dst,const Size& size,int border) {
    static const auto call=original<decltype(&pyrDown)>("_ZN2cv7pyrDownERKNS_11_InputArrayERKNS_12_OutputArrayERKNS_5Size_IiEEi");
    Step s("pyrDown",size.height);
    if(serial_pyramid) {
        in_pyrdown=true;
        try { call(src,dst,size,border); }
        catch(...) { in_pyrdown=false;throw; }
        in_pyrdown=false;
        return;
    }
    call(src,dst,size,border);
}
}
