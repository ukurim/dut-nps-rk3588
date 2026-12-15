#pragma once
#include <opencv2/opencv.hpp>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/resource.h>

namespace pyr_ab {
constexpr int border = 21;
using Counter = std::int64_t;
struct Metrics {
    Counter begin, end, owner_cpu, process_cpu, minor_faults, major_faults;
    Counter voluntary_switches, involuntary_switches, mats, reused, input_alias;
    Counter checked_mats;
};
inline thread_local Metrics last{};

inline Counter clock_ns(clockid_t clock) {
    timespec stamp{};
    if(clock_gettime(clock,&stamp)) throw std::runtime_error("clock_gettime failed");
    return Counter(stamp.tv_sec)*1000000000+stamp.tv_nsec;
}

struct InputPlanes {
    std::array<cv::Mat,2> stores;
    int next=0;
    const bool alias=std::getenv("NPS_PYR_ALIAS")!=nullptr;
    void resize(const cv::Mat& gray,cv::Mat& half,cv::Size size) {
        if(!alias) {
            cv::resize(gray,half,size);
            return;
        }
        // The previous frame remains available to LK until this step finishes.
        cv::Mat& store=stores[next];
        next=1-next;
        store.create(size.height+2*border,size.width+2*border,CV_8UC1);
        half=store(cv::Rect(border,border,size.width,size.height));
        cv::resize(gray,half,size);
        cv::copyMakeBorder(half,store,border,border,border,border,
                           cv::BORDER_REFLECT_101|cv::BORDER_ISOLATED);
    }
};

inline cv::Mat pixels_only(const cv::Mat& in) {
    // Corner detection must see a standalone image, including its original edge behavior.
    return in.isSubmatrix() ? cv::Mat(in.size(),in.type(),in.data,in.step) : in;
}

inline void check_pyramid(const cv::Mat& image,const std::vector<cv::Mat>& got) {
    std::vector<cv::Mat> expected;
    cv::buildOpticalFlowPyramid(pixels_only(image),expected,{border,border},3,true,
                                cv::BORDER_REFLECT_101,cv::BORDER_CONSTANT,false);
    CV_Assert(got.size()==expected.size());
    for(size_t i=0;i<expected.size();++i) {
        cv::Mat a=expected[i],b=got[i];
        a.adjustROI(border,border,border,border);
        b.adjustROI(border,border,border,border);
        CV_Assert(a.size()==b.size() && a.type()==b.type());
        for(int row=0;row<a.rows;++row) {
            CV_Assert(std::memcmp(a.ptr(row),b.ptr(row),a.cols*a.elemSize())==0);
        }
        ++last.checked_mats;
    }
}

class Builder {
    const bool trace_=std::getenv("NPS_PYR_TRACE")!=nullptr;
    const bool verify_=std::getenv("NPS_PYR_VERIFY")!=nullptr;
public:
    void run(const cv::Mat& image,std::vector<cv::Mat>& out) const {
        std::array<const uchar*,8> before{};
        rusage start_usage{},end_usage{};
        if(trace_) {
            CV_Assert(out.size()<=before.size());
            for(size_t i=0;i<out.size();++i) before[i]=out[i].datastart;
            last={};
            getrusage(RUSAGE_THREAD,&start_usage);
            last.process_cpu=clock_ns(CLOCK_PROCESS_CPUTIME_ID);
            last.owner_cpu=clock_ns(CLOCK_THREAD_CPUTIME_ID);
            last.begin=clock_ns(CLOCK_MONOTONIC);
        }
        cv::buildOpticalFlowPyramid(image,out,{border,border},3,true,
                                    cv::BORDER_REFLECT_101,cv::BORDER_CONSTANT,image.isSubmatrix());
        if(trace_) {
            last.end=clock_ns(CLOCK_MONOTONIC);
            last.owner_cpu=clock_ns(CLOCK_THREAD_CPUTIME_ID)-last.owner_cpu;
            last.process_cpu=clock_ns(CLOCK_PROCESS_CPUTIME_ID)-last.process_cpu;
            getrusage(RUSAGE_THREAD,&end_usage);
            last.minor_faults=end_usage.ru_minflt-start_usage.ru_minflt;
            last.major_faults=end_usage.ru_majflt-start_usage.ru_majflt;
            last.voluntary_switches=end_usage.ru_nvcsw-start_usage.ru_nvcsw;
            last.involuntary_switches=end_usage.ru_nivcsw-start_usage.ru_nivcsw;
            last.mats=out.size();
            CV_Assert(out.size()<=before.size());
            for(size_t i=0;i<out.size();++i) last.reused+=out[i].datastart==before[i];
            last.input_alias=out[0].data==image.data;
        }
        if(verify_) check_pyramid(image,out);
    }
};
}
