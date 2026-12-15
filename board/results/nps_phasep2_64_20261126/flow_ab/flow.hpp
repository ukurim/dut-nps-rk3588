#pragma once
#include <opencv2/opencv.hpp>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

namespace nps_flow {
using Count=std::int64_t;
struct Stats {
    Count calls=0, points=0, valid=0, masked=0, checked=0, wall_ns=0, cpu_ns=0;
};
inline thread_local Stats stats[2];
inline Count now(clockid_t which) {
    timespec t{};
    if(clock_gettime(which,&t)!=0) throw std::runtime_error("LK clock read failed");
    return Count(t.tv_sec)*1000000000+t.tv_nsec;
}
inline cv::Size level_zero_size(const std::vector<cv::Mat>& pyramid) {return pyramid.at(0).size();}
inline cv::Size level_zero_size(const cv::Mat& image) {return image.size();}

// OpenCV 4.2 tests the final translated window once more when photometric errors are requested.
inline bool valid_final_window(const cv::Point2f& point,cv::Size size,cv::Size window) {
    const int x=cvFloor(point.x-(window.width-1)*.5f);
    const int y=cvFloor(point.y-(window.height-1)*.5f);
    return x>=-window.width && x<size.width && y>=-window.height && y<size.height;
}

// Group nearby window reads; scatter every result back before point filtering and RANSAC.
struct TileOrder {
    std::vector<int> offsets,tile_of;
    std::vector<size_t> original_index;
    std::vector<cv::Point2f> input,output;
    std::vector<uchar> valid;
    std::vector<float> error;
    void prepare(const std::vector<cv::Point2f>& pts,cv::Size size) {
        constexpr int edge=32;
        const int cols=(size.width+edge-1)/edge,rows=(size.height+edge-1)/edge;
        offsets.assign(cols*rows,0);
        original_index.resize(pts.size());
        tile_of.resize(pts.size());
        input.resize(pts.size());
        for(size_t i=0;i<pts.size();++i) {
            const int x=std::clamp(cvFloor(pts[i].x)/edge,0,cols-1);
            const int y=std::clamp(cvFloor(pts[i].y)/edge,0,rows-1);
            tile_of[i]=y*cols+x;
            ++offsets[tile_of[i]];
        }
        int next=0;
        for(int& count:offsets) {
            const int start=next;
            next+=count;
            count=start;
        }
        for(size_t i=0;i<pts.size();++i) {
            const auto at=offsets[tile_of[i]]++;
            input[at]=pts[i];
            original_index[at]=i;
        }
    }
};

template<class Image>
void run(const Image& previous,const Image& image,const std::vector<cv::Point2f>& points,
         std::vector<cv::Point2f>& forward,std::vector<uchar>& status,std::vector<float>& errors,
         unsigned branch) {
    static const bool omit=std::getenv("NPS_FLOW_NO_ERROR")!=nullptr;
    static const bool tile=std::getenv("NPS_FLOW_TILE")!=nullptr;
    static const bool record=std::getenv("NPS_FLOW_METRICS")!=nullptr;
    static const bool verify=std::getenv("NPS_FLOW_COMPARE")!=nullptr;
    const cv::Size window{21,21};
    const Count cpu=record ? now(CLOCK_THREAD_CPUTIME_ID) : 0;
    const Count start=record ? now(CLOCK_MONOTONIC) : 0;
    Count masked=0;
    if(tile && branch==0) {
        static thread_local TileOrder order;
        order.prepare(points,level_zero_size(image));
        cv::calcOpticalFlowPyrLK(previous,image,order.input,order.output,order.valid,order.error,window);
        forward.resize(points.size());
        status.resize(points.size());
        errors.resize(points.size());
        for(size_t i=0;i<points.size();++i) {
            const size_t dst=order.original_index[i];
            forward[dst]=order.output[i];
            status[dst]=order.valid[i];
            errors[dst]=order.error[i];
        }
    } else if(omit) {
        cv::calcOpticalFlowPyrLK(previous,image,points,forward,status,cv::noArray(),window);
        const cv::Size size=level_zero_size(image);
        for(size_t i=0;i<status.size();++i) {
            if(status[i] && !valid_final_window(forward[i],size,window)) {
                status[i]=0;
                ++masked;
            }
        }
    } else {
        cv::calcOpticalFlowPyrLK(previous,image,points,forward,status,errors,window);
    }
    auto& s=stats[branch];
    if(record) {
        s.wall_ns+=now(CLOCK_MONOTONIC)-start;
        s.cpu_ns+=now(CLOCK_THREAD_CPUTIME_ID)-cpu;
        ++s.calls;
        s.points+=points.size();
        s.valid+=std::count(status.begin(),status.end(),uchar(1));
        s.masked+=masked;
    }
    if(verify && (omit || tile)) {
        std::vector<cv::Point2f> ref;
        std::vector<uchar> flags;
        std::vector<float> photo;
        cv::calcOpticalFlowPyrLK(previous,image,points,ref,flags,photo,window);
        CV_Assert(status==flags && ref.size()==forward.size());
        CV_Assert(ref.empty() || std::memcmp(ref.data(),forward.data(),ref.size()*sizeof(ref[0]))==0);
        s.checked+=ref.size();
    }
}
}
