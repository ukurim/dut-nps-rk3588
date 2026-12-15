#include "rknn_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <openssl/sha.h>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

extern "C" int rknn_mem_sync(rknn_context, rknn_tensor_mem*, int);
extern "C" void dut_pack_rgb2(const uint8_t*, size_t, __fp16*, int, int, int, const __fp16*);
extern "C" void pack_with_presence(const uint8_t*, uint16_t*, const uint16_t*, size_t, uint16_t*);
extern "C" int dut_candidates(const __fp16*, const __fp16*, int, int, int, int, int, int, float, double*);

extern "C" int dut_nms(double*,int,float,int,int,int,int,int,int);

namespace {
constexpr int side = 640;
constexpr int cells = 8400;
constexpr int to_device = 1, from_device = 2;
using Stamp = std::array<int64_t,4>;
using Box = std::array<double,5>;
int64_t ns(clockid_t clock = CLOCK_MONOTONIC) {
    timespec t{};
    clock_gettime(clock,&t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
double ms(int64_t a,int64_t b) {return (b-a)*1e-6;}
void require(bool ok,const std::string& why) {if (!ok) throw std::runtime_error(why);}
void check(int status,const std::string& op) {
    if (status) throw std::runtime_error(op+": "+std::to_string(status));
}

class Library {
    void* handle;
public:
    explicit Library(const std::string& path) : handle(dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL)) {
        if (!handle) throw std::runtime_error(dlerror());
    }
    ~Library() {dlclose(handle);}
    template<class T> T get(const char* name) const {
        auto* symbol = dlsym(handle,name);
        require(symbol != nullptr,name);
        return reinterpret_cast<T>(symbol);
    }
};

class Capture {
    using Start = int(*)(void*,const char*,int,int);
    using Pull = int(*)(void*,int,int*,int64_t*,uint8_t**);
    using Timeline = int(*)(void*,int,int64_t*);
    Library lib;
    void* handle=nullptr;
    const Start start=lib.get<Start>("mot_start_window");
    const Pull pull=lib.get<Pull>("mot_next_at");
    const Timeline timeline=lib.get<Timeline>("mot_window_times");
    void checked(int status) const {
        if (status) throw std::runtime_error(lib.get<const char*(*)()>("mot_error")());
    }
public:
    explicit Capture(const std::string& path) : lib(path) {
        checked(lib.get<int(*)(void**,const char*)>("mot_open")(&handle,nullptr));
        lib.get<void(*)(int)>("opencv_threads")(2);
    }
    ~Capture() {lib.get<void(*)(void*)>("mot_close")(handle);}
    void open(const std::string& video,int count,bool live) {checked(start(handle,video.c_str(),count,live));}
    cv::Mat next(int slot,Stamp& stamps) {
        int dimensions[2];
        uint8_t* rgb=nullptr;
        const auto status=pull(handle,slot,dimensions,stamps.data(),&rgb);
        if (status && std::string(lib.get<const char*(*)()>("mot_error")())=="MPP stream ended before requested prefix")
            return {};
        checked(status);
        return cv::Mat(dimensions[0],dimensions[1],CV_8UC3,rgb);
    }
    std::vector<Stamp> times(int count) {
        std::vector<Stamp> stamps(count);
        checked(timeline(handle,count,stamps[0].data()));
        return stamps;
    }
};

struct MotionTrace {
    int64_t pyramid_end,flow_end,selection_end,affine_ready,residual_start,residual_done,tracker_done;
    int64_t residual_marks[8];
    double corner_ms,reuse_gate_ms;
    int32_t previous_points,tracked_points,inliers,refreshed;
};
struct MotionResult {
    std::array<double,6> affine{};
    std::vector<uint8_t> plane=std::vector<uint8_t>(side*side);
    int64_t start=0,gray=0,ready=0;
    double cpu=0;
    MotionTrace trace{};
    std::promise<void> notice;
    std::future<void> ready_future;
    void reset() {notice=std::promise<void>(); ready_future=notice.get_future(); ready=0;}
};

class Motion {
    using Run = int(*)(void*,const uint8_t*,int,int,size_t,double*,uint8_t*,int64_t*,void(*)(),MotionTrace*);
    Library lib;
    void* handle;
    const Run run=lib.get<Run>("nps_motion_run");
    // FullMotion may publish from its asynchronous residual helper. The ABI
    // callback has no userdata and this executable owns one ordered GMC worker.
    static std::atomic<MotionResult*> running;
    static void ready() {
        auto* result=running.load();
        result->ready=ns();
        result->notice.set_value();
    }
public:
    explicit Motion(const std::string& path) : lib(path),handle(lib.get<void*(*)(int)>("nps_motion_open")(1)) {
        require(handle!=nullptr,"Open GMC");
    }
    ~Motion() {lib.get<void(*)(void*)>("nps_motion_close")(handle);}
    void step(const cv::Mat& rgb,MotionResult& out) {
        running.store(&out);
        auto cpu=ns(CLOCK_THREAD_CPUTIME_ID);
        out.start=ns();
        const int status=run(handle,rgb.data,rgb.rows,rgb.cols,out.plane.size(),out.affine.data(),
                             out.plane.data(),&out.gray,ready,&out.trace);
        out.cpu=ms(cpu,ns(CLOCK_THREAD_CPUTIME_ID));
        running.store(nullptr);
        if (status || !out.ready) {
            auto error=std::make_exception_ptr(std::runtime_error(lib.get<const char*(*)()>("nps_motion_error")()));
            if (!out.ready) out.notice.set_exception(error);
            std::rethrow_exception(error);
        }
    }
};
std::atomic<MotionResult*> Motion::running{nullptr};

class Worker {
    std::mutex lock;
    std::condition_variable ready;
    std::deque<std::packaged_task<void()>> pending;
    bool stop=false;
    std::thread thread{[this] {
        while (true) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> held(lock);
                ready.wait(held,[this] {return stop || !pending.empty();});
                if (pending.empty()) return;
                task=std::move(pending.front());
                pending.pop_front();
            }
            task();
        }
    }};
public:
    ~Worker() {
        {std::lock_guard<std::mutex> held(lock); stop=true;}
        ready.notify_one();
        thread.join();
    }
    std::future<void> submit(std::function<void()> job) {
        std::packaged_task<void()> task(std::move(job));
        auto done=task.get_future();
        {std::lock_guard<std::mutex> held(lock); pending.push_back(std::move(task));}
        ready.notify_one();
        return done;
    }
};

uint32_t bytes(const rknn_tensor_attr& a) {return a.size_with_stride ? a.size_with_stride : a.size;}
class Graph {
    std::vector<rknn_tensor_mem*> owned;
public:
    rknn_context ctx{};
    std::map<std::string,rknn_tensor_attr> inputs,outputs;
    size_t allocated=0;
    Graph(const std::string& model,rknn_core_mask mask) {
        check(rknn_init(&ctx,const_cast<char*>(model.c_str()),0,0,nullptr),"init "+model);
        try {
            check(rknn_set_core_mask(ctx,mask),"core mask");
            rknn_input_output_num counts{};
            check(rknn_query(ctx,RKNN_QUERY_IN_OUT_NUM,&counts,sizeof(counts)),"query counts");
            for (unsigned i=0;i<counts.n_input;++i) {
                auto a=query(i,RKNN_QUERY_NATIVE_INPUT_ATTR);
                inputs.emplace(a.name,a);
            }
            for (unsigned i=0;i<counts.n_output;++i) {
                auto a=query(i,RKNN_QUERY_NATIVE_OUTPUT_ATTR);
                outputs.emplace(a.name,a);
            }
        } catch (...) {
            rknn_destroy(ctx);
            throw;
        }
    }
    ~Graph() {
        for (auto i=owned.rbegin();i!=owned.rend();++i) rknn_destroy_mem(ctx,*i);
        rknn_destroy(ctx);
    }
    rknn_tensor_attr query(unsigned index,rknn_query_cmd command) {
        rknn_tensor_attr a{};
        a.index=index;
        check(rknn_query(ctx,command,&a,sizeof(a)),"query tensor");
        return a;
    }
    rknn_tensor_mem* bind(rknn_tensor_attr a,rknn_tensor_mem* share=nullptr) {
        auto* memory=share ? rknn_create_mem_from_fd(ctx,share->fd,share->virt_addr,bytes(a),share->offset)
                           : rknn_create_mem(ctx,bytes(a));
        require(memory!=nullptr,"allocate "+std::string(a.name));
        owned.push_back(memory);
        if (!share) allocated+=memory->size;
        a.pass_through=1;
        check(rknn_set_io_mem(ctx,memory,&a),"bind "+std::string(a.name));
        return memory;
    }
    void sync(rknn_tensor_mem* memory,int direction) {check(rknn_mem_sync(ctx,memory,direction),"sync");}
    void execute() {check(rknn_run(ctx,nullptr),"execute graph");}
};
struct Geometry {int width,height,w,h,x,y;};
Geometry geometry(const cv::Mat& rgb) {
    double scale=double(side)/std::max(rgb.cols,rgb.rows);
    int w=std::min(side,int(std::ceil(rgb.cols*scale))),h=std::min(side,int(std::ceil(rgb.rows*scale)));
    return {rgb.cols,rgb.rows,w,h,(side-w)/2,(side-h)/2};
}
struct Head {
    int blocks,h,w,lanes,channels,span;
    rknn_tensor_mem* memory;
    const __fp16* data() const {return static_cast<const __fp16*>(memory->virt_addr);}
};

std::string digest(const void* data,size_t size) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(static_cast<const unsigned char*>(data),size,hash);
    std::ostringstream out;
    for (auto value:hash) out<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(value);
    return out.str();
}

class Detector {
    Graph front,rear;
    rknn_tensor_mem *rgb,*residual,*active;
    std::map<std::string,Head> heads;
    std::array<__fp16,256> lut;
    std::array<double,cells*5> candidates;
    std::array<int,4> padding{};
public:
    explicit Detector(const std::string& directory)
        : front(directory+"/front.rknn",RKNN_NPU_CORE_0),rear(directory+"/rear.rknn",RKNN_NPU_CORE_1) {
        for (int i=0;i<256;++i) lut[i]=float(i)/255.f;
        rgb=front.bind(front.inputs.at("rgb"));
        residual=rear.bind(rear.inputs.at("residual"));
        active=rear.bind(rear.inputs.at("active"));
        for (auto* m:{rgb,residual,active}) std::fill_n(static_cast<uint8_t*>(m->virt_addr),m->size,0);
        for (int p:{3,4,5}) {
            std::string name="rgb_p"+std::to_string(p);
            auto a=front.outputs.at(name),b=rear.inputs.at(name);
            require(a.n_dims==5 && b.n_dims==5 && a.fmt==RKNN_TENSOR_NC1HWC2 && a.fmt==b.fmt
                    && a.type==RKNN_TENSOR_FLOAT16 && a.type==b.type && a.dims[0]==1 && b.dims[0]==1
                    && a.dims[1]>=b.dims[1] && std::equal(a.dims+2,a.dims+5,b.dims+2)
                    && (a.w_stride?a.w_stride:a.dims[3])==(b.w_stride?b.w_stride:b.dims[3])
                    && (a.h_stride?a.h_stride:a.dims[2])==(b.h_stride?b.h_stride:b.dims[2])
                    && bytes(a)>=bytes(b),"feature layout "+name);
            rear.bind(b,front.bind(a));
            for (auto prefix:{"reg_p","cls_p"}) {
                const std::string key=prefix+std::to_string(p);
                auto at=rear.outputs.at(key);
                auto logical=rear.query(at.index,RKNN_QUERY_OUTPUT_ATTR);
                int w=std::max(at.dims[3],at.w_stride),h=std::max(at.dims[2],at.h_stride),span=side>>p;
                require(at.n_dims==5 && at.dims[0]==1 && at.type==RKNN_TENSOR_FLOAT16
                        && at.fmt==RKNN_TENSOR_NC1HWC2 && at.dims[4]==8 && w>=span && h>=span
                        && at.dims[1]*8>=logical.dims[1] && bytes(at)>=at.dims[1]*w*h*16,"head "+key);
                heads.emplace(key,Head{int(at.dims[1]),h,w,8,int(logical.dims[1]),span,rear.bind(at)});
            }
        }
    }
    size_t allocated() const {return front.allocated+rear.allocated;}
    void prepare_rgb(const cv::Mat& image,const Geometry& g) {
        auto* out=static_cast<__fp16*>(rgb->virt_addr);
        std::array<int,4> geo{g.x,g.y,g.w,g.h};
        if (padding!=geo) { std::fill_n(out,side*side*3,lut[114]); padding=geo; }
        auto* roi=out+(g.y*side+g.x)*3;
        require(image.rows==g.h*2 && image.cols==g.w*2 && g.w>=8,"DUT native experiment expects exact 2:1 RGB geometry");
        dut_pack_rgb2(image.data,image.step,roi,side*3,g.w,g.h,lut.data());
    }
    std::array<int64_t,2> prefix(double& sync) {
        auto a=ns();
        front.sync(rgb,to_device);
        auto b=ns();
        front.execute();
        auto c=ns();
        sync=ms(a,b);
        return {b,c};
    }
    bool prepare_residual(const MotionResult& motion) {
        pack_with_presence(motion.plane.data(),static_cast<uint16_t*>(residual->virt_addr),
                           reinterpret_cast<const uint16_t*>(lut.data()),motion.plane.size(),
                           static_cast<uint16_t*>(active->virt_addr));
        return *static_cast<__fp16*>(active->virt_addr)!=0;
    }
    std::array<int64_t,2> suffix(double& sync,double& read) {
        auto a=ns();
        rear.sync(residual,to_device);
        rear.sync(active,to_device);
        auto b=ns();
        rear.execute();
        auto c=ns();
        for (const auto& item:heads) rear.sync(item.second.memory,from_device);
        read=ms(c,ns());
        sync=ms(a,b);
        return {b,c};
    }
    std::vector<Box> decode(const Geometry& g,float threshold) {
        size_t count=0;
        for (int p:{3,4,5}) {
            auto suffix=std::to_string(p);
            auto& r=heads.at("reg_p"+suffix);
            auto& c=heads.at("cls_p"+suffix);
            int n=dut_candidates(r.data(),c.data(),r.span,1<<p,r.w,r.h,c.w,r.lanes,
                                 static_cast<__fp16>(threshold),candidates.data()+count*5);
            require(n>=0,"Invalid probability");
            count+=n;
        }
        int kept=dut_nms(candidates.data(),count,threshold,g.x,g.y,g.w,g.h,g.width,g.height);
        require(kept>=0,"OpenCV NMS failed");
        std::vector<Box> out(kept);
        for (int i=0;i<kept;++i)
            std::copy_n(candidates.data()+5*i,5,out[i].data());
        return out;
    }
    std::map<std::string,std::string> hashes(const MotionResult& m) const {
        std::map<std::string,std::string> out={
            {"rgb",digest(rgb->virt_addr,side*side*3*2)},{"affine",digest(m.affine.data(),sizeof(m.affine))},
            {"residual",digest(m.plane.data(),m.plane.size())}};
        for (auto& item:heads) {
            auto& a=item.second;
            std::vector<uint16_t> logical(a.channels*a.span*a.span);
            auto* data=static_cast<const uint16_t*>(a.memory->virt_addr);
            size_t i=0;
            for (int c=0;c<a.channels;++c)
                for (int y=0;y<a.span;++y)
                    for (int x=0;x<a.span;++x)
                        logical[i++]=data[((c/8*a.h+y)*a.w+x)*8+c%8];
            out[item.first]=digest(logical.data(),logical.size()*2);
        }
        return out;
    }
};

struct Row {
    Stamp stamps{};
    int64_t pulled=0,coarse=0,previous=-1;
    int frame=0,slot=0;
    std::array<int64_t,2> front{},rear{};
    std::map<std::string,double> stats;
    std::map<std::string,std::string> hashes;
    std::vector<Box> boxes;
    bool active=false;
};
struct Slot {
    explicit Slot(const std::string& dir) : detector(dir) {}
    Detector detector;
    Row row;
    MotionResult motion;
    cv::Mat rgb;
    Geometry geo{};
    std::future<void> motion_done,front_done,complete;
};

void front_stage(Slot& slot) {
    auto& r=slot.row;
    const auto cpu=ns(CLOCK_THREAD_CPUTIME_ID),a=ns();
    slot.geo=geometry(slot.rgb);
    slot.detector.prepare_rgb(slot.rgb,slot.geo);
    const auto b=ns();
    double sync;
    r.front=slot.detector.prefix(sync);
    r.stats["front_sync_ms"]=sync;
    r.stats["rgb_prepare_ms"]=ms(a,b);
    r.stats["detector_queue_ms"]=ms(r.pulled,a);
    r.stats["front_cpu_ms"]=ms(cpu,ns(CLOCK_THREAD_CPUTIME_ID));
}

void rear_stage(Slot& slot,float threshold,bool fingerprints) {
    auto& r=slot.row;
    const auto cpu=ns(CLOCK_THREAD_CPUTIME_ID),a=ns();
    slot.front_done.get();
    slot.motion.ready_future.get();
    const auto b=ns();
    r.active=slot.detector.prepare_residual(slot.motion);
    const auto c=ns();
    double sync,read;
    r.rear=slot.detector.suffix(sync,read);
    const auto d=ns();
    r.boxes=slot.detector.decode(slot.geo,threshold);
    r.coarse=ns();
    r.stats["rear_cpu_ms"]=ms(cpu,ns(CLOCK_THREAD_CPUTIME_ID));
    r.stats["rear_queue_ms"]=ms(r.front[1],std::max(a,r.front[1]));
    r.stats["wait_residual_ms"]=ms(std::max(a,r.front[1]),std::max({a,r.front[1],slot.motion.ready}));
    r.stats["join_wait_ms"]=ms(std::max(a,r.front[1]),b);
    r.stats["residual_pack_ms"]=ms(b,c);
    r.stats["front_npu_ms"]=ms(r.front[0],r.front[1]);
    r.stats["rear_npu_ms"]=ms(r.rear[0],r.rear[1]);
    r.stats["npu_ms"]=r.stats["front_npu_ms"]+r.stats["rear_npu_ms"];
    r.stats["input_sync_ms"]=r.stats["front_sync_ms"]+sync;
    r.stats["output_read_ms"]=read;
    r.stats["dfl_nms_ms"]=ms(d,r.coarse);
    r.stats["mpp_to_coarse_ms"]=ms(r.stamps[1],r.coarse);
    r.stats["mpp_out_to_coarse_ms"]=ms(r.stamps[2],r.coarse);
    if (fingerprints) r.hashes=slot.detector.hashes(slot.motion);
}

void write(std::ostream& out,const std::vector<Row>& rows,const std::vector<Stamp>& source,size_t dma,bool live) {
    out<<std::setprecision(17)<<"{\"implementation\":\"cpp\",\"cross\":true,\"depth\":2,\"optimizat"
       <<"ions\":[\"rgb\",\"gate\",\"output\",\"dfl\"],\"phase\":\""<<(live?"live":"fixed")
       <<"\",\"dma_bound_bytes\":"<<dma<<",\"frames_in\":"<<source.size()<<",\"frames_out\":"<<rows.size()<<",\"frames\":[";
    bool comma=false;
    for (auto& r:rows) {
        if (comma) out<<',';
        comma=true;
        out<<"\n{\"pts\":"<<r.stamps[0]<<",\"ingress\":"<<r.stamps[1]<<",\"decoded\":"<<r.stamps[2]
           <<",\"pulled\":"<<r.pulled<<",\"coarse\":"<<r.coarse<<",\"frame\":"<<r.frame
           <<",\"slot\":"<<r.slot<<",\"previous_pts\":";
        if (r.previous<0) out<<"null"; else out<<r.previous;
        out<<",\"front_run_ns\":["<<r.front[0]<<','<<r.front[1]<<"],\"rear_run_ns\":["<<r.rear[0]<<','<<r.rear[1]
           <<"],\"active\":"<<(r.active?"true":"false")<<",\"boxes\":[";
        for (size_t i=0;i<r.boxes.size();++i) {
            if(i) out<<',';
            const auto& b=r.boxes[i];
            out<<'['<<b[0]<<','<<b[1]<<','<<b[2]<<','<<b[3]<<','<<b[4]<<']';
        }
        out<<']';
        for (const auto& pair:r.stats) out<<",\""<<pair.first<<"\":"<<pair.second;
        if (!r.hashes.empty()) {
            out<<",\"sha256\":{";
            bool sep=false;
            for (const auto& pair:r.hashes) {
                if (sep) out<<',';
                sep=true;
                out<<'"'<<pair.first<<"\":\""<<pair.second<<'"';
            }
            out<<'}';
        }
        out<<'}';
    }
    out<<"],\"source_times\":[";
    for (size_t i=0;i<source.size();++i) {
        if(i) out<<',';
        auto s=source[i];
        out<<'['<<s[0]<<','<<s[1]<<','<<s[2]<<','<<s[3]<<']';
    }
    out<<"]}\n";
}
} // namespace

int main(int argc,char** argv) try {
    require(argc==8 || argc==9,"Usage: dut_native CAPTURE MOTION MODEL_DIR VIDEO OUT FRAMES live|fixed [hash]");
    const int count=std::stoi(argv[6]);
    const std::string phase=argv[7];
    require(count>0 && (phase=="live" || phase=="fixed"),"Invalid replay window");
    const bool live=phase=="live";
    for (const char* key:{"LK87_SKIP_GRID","LK87_PAIR_FALLBACK","LK87_STRIPE_RESCUE","LK_OVERLAP_FULL_PYRAMID",
                          "LK_RESCUE_OWN_LANES","LK_RESCUE_BIG","LK_STRIPE_FIRST_REFRESH"}) setenv(key,"1",1);
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    for (int i=4;i<8;++i) CPU_SET(i,&cpus);
    require(!sched_setaffinity(0,sizeof(cpus),&cpus),"Apply A76 affinity");
    Capture capture(argv[1]);
    Motion motion(argv[2]);
    std::array<Slot,2> slots{Slot(argv[3]),Slot(argv[3])};
    int initialized=0;
    for (auto& s:slots) {
        const int warmups=initialized++ ? 1:8;
        for (int warmup=0;warmup<warmups;++warmup) {
            double sync,read;
            s.detector.prefix(sync);
            s.detector.suffix(sync,read);
        }
    }
    Worker motion_worker,front_worker,rear_worker;
    std::vector<Row> rows;
    std::deque<Slot*> pending;
    auto retire=[&] {
        auto* s=pending.front();
        s->complete.get();
        s->motion_done.get();
        s->row.stats["motion_ms"]=ms(s->motion.start,s->motion.ready);
        s->row.stats["motion_thread_cpu_ms"]=s->motion.cpu;
        s->row.stats["lk_after_gray_ms"]=ms(s->motion.gray,s->motion.trace.affine_ready);
        s->row.stats["residual_ms"]=ms(s->motion.trace.residual_start,s->motion.trace.residual_done);
        rows.push_back(std::move(s->row));
        pending.pop_front();
    };
    capture.open(argv[4],count,live);
    int64_t previous=-1;
    for (int i=0;i<count;++i) {
        auto a=ns();
        if (pending.size()==slots.size()) retire();
        double wait=ms(a,ns());
        auto& s=slots[i%slots.size()];
        s.row={};
        s.row.previous=previous;
        s.row.slot=i%slots.size();
        s.rgb=capture.next(s.row.slot,s.row.stamps);
        if (s.rgb.empty()) {
            require(live,"Unexpected end during fixed replay");
            break;
        }
        s.row.pulled=ns();
        previous=s.row.stamps[0];
        s.row.stats["slot_wait_ms"]=wait;
        s.row.stats["decode_mpp_ms"]=ms(s.row.stamps[1],s.row.stamps[2]);
        s.row.stats["queue_to_pull_ms"]=ms(s.row.stamps[2],s.row.stamps[3]);
        s.row.stats["rga_ms"]=ms(s.row.stamps[3],s.row.pulled);
        s.motion.reset();
        s.motion_done=motion_worker.submit([&s,&motion]{motion.step(s.rgb,s.motion);});
        s.front_done=front_worker.submit([&s]{front_stage(s);});
        s.complete=rear_worker.submit([&s,argc]{rear_stage(s,.25f,argc==9);});
        pending.push_back(&s);
    }
    while (!pending.empty()) retire();
    auto source=capture.times(count);
    auto it=source.begin();
    for (auto& r:rows) {
        it=std::find_if(it,source.end(),[&](auto& s){return s[0]==r.stamps[0];});
        require(it!=source.end() && (*it)[1]==r.stamps[1],"DUT source PTS mismatch");
        r.frame=std::distance(source.begin(),it)+1;
        ++it;
    }
    require(live || int(rows.size())==count,"Incomplete fixed replay");
    std::ofstream out(argv[5]);
    require(bool(out),"Open results");
    write(out,rows,source,slots[0].detector.allocated()+slots[1].detector.allocated(),live);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
