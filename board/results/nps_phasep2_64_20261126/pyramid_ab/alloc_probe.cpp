#include "pyramid.hpp"
#include <atomic>
#include <iostream>

// Isolated process running only resize, border preparation and pyramid construction.
class CountingAllocator final : public cv::MatAllocator {
    cv::MatAllocator* base_=cv::Mat::getDefaultAllocator();
public:
    mutable std::atomic<int64_t> calls{0}, bytes{0};
    cv::UMatData* allocate(int dims,const int* sizes,int type,void* data,size_t* step,
                           cv::AccessFlag flags,cv::UMatUsageFlags usage) const override {
        auto* result=base_->allocate(dims,sizes,type,data,step,flags,usage);
        if(result && !data) {
            ++calls;
            bytes+=int64_t(result->size);
        }
        return result;
    }
    bool allocate(cv::UMatData* data,cv::AccessFlag flags,cv::UMatUsageFlags usage) const override {
        return base_->allocate(data,flags,usage);
    }
    void deallocate(cv::UMatData* data) const override {base_->deallocate(data);}
};

int main(int argc,char** argv) {
    if(argc!=3 && argc!=4) return 2;
    const int width=std::stoi(argv[1]), height=std::stoi(argv[2]);
    cv::setNumThreads(argc==4 ? std::stoi(argv[3]) : 4);
    cv::Mat gray(height,width,CV_8U);
    cv::RNG(21661).fill(gray,cv::RNG::UNIFORM,0,256);
    CountingAllocator counter;
    auto* original=cv::Mat::getDefaultAllocator();
    cv::Mat::setDefaultAllocator(&counter);
    {
        pyr_ab::InputPlanes planes;
        pyr_ab::Builder builder;
        cv::Mat prev_half;
        std::vector<cv::Mat> previous,current;
        std::cout<<"frame,resize_mat_allocs,resize_mat_bytes,pyramid_mat_allocs,pyramid_mat_bytes,resize_ns,pyramid_ns,owner_ns,process_ns,stable,alias\n";
        for(int frame=1;frame<=100;++frame) {
            const int64_t c0=counter.calls,b0=counter.bytes;
            const int64_t t0=pyr_ab::clock_ns(CLOCK_MONOTONIC);
            cv::Mat half;
            planes.resize(gray,half,{width/2,height/2});
            const int64_t t1=pyr_ab::clock_ns(CLOCK_MONOTONIC);
            const int64_t c1=counter.calls,b1=counter.bytes;
            builder.run(half,current);
            const auto& m=pyr_ab::last;
            std::cout<<frame<<','<<c1-c0<<','<<b1-b0<<','<<counter.calls-c1<<','<<counter.bytes-b1<<','
                     <<t1-t0<<','<<m.end-m.begin<<','<<m.owner_cpu<<','<<m.process_cpu<<','<<m.reused<<','<<m.input_alias<<'\n';
            previous.swap(current);
            prev_half=half;
        }
    }
    cv::Mat::setDefaultAllocator(original);
}
