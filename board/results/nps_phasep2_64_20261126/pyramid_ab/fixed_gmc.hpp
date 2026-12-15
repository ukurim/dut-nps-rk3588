#pragma once

#include <array>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace {
thread_local bool fixed_affine_scope=false;
std::atomic<unsigned long> fixed_lk_calls{0}, fixed_affine_calls{0};

class FixedGmcWorkers {
    static constexpr int lanes=4;
    std::array<std::thread,lanes-1> workers_;
    std::array<std::exception_ptr,lanes> failures_;
    std::mutex submit_, state_;
    std::condition_variable ready_, done_;
    const cv::ParallelLoopBody* body_=nullptr;
    cv::Range range_;
    unsigned long generation_=0;
    int pending_=0;
    bool stopping_=false;

    cv::Range chunk(int lane) const {
        return {range_.start+range_.size()*lane/lanes,range_.start+range_.size()*(lane+1)/lanes};
    }
    void execute(int lane,const cv::ParallelLoopBody& body,cv::Range part) noexcept {
        try { if(!part.empty()) body(part); }
        catch(...) { failures_[lane]=std::current_exception(); }
    }
    void worker(int lane) {
        unsigned long last=0;
        std::unique_lock<std::mutex> lock(state_);
        for(;;) {
            ready_.wait(lock,[&] { return stopping_ || generation_!=last; });
            if(stopping_) return;
            last=generation_;
            const auto part=chunk(lane);
            const auto* body=body_;
            lock.unlock();
            execute(lane,*body,part);
            lock.lock();
            if(--pending_==0) done_.notify_one();
        }
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lock(state_);
            stopping_=true;
        }
        ready_.notify_all();
        for(auto& worker:workers_) if(worker.joinable()) worker.join();
    }
public:
    FixedGmcWorkers() {
        try {
            for(int lane=1;lane<lanes;++lane)
                workers_[lane-1]=std::thread([this,lane] { worker(lane); });
        } catch(...) { stop(); throw; }
    }
    ~FixedGmcWorkers() { stop(); }
    void run(cv::Range range,const cv::ParallelLoopBody& body) {
        if(range.size()<lanes) {
            if(!range.empty()) body(range);
            return;
        }
        std::lock_guard<std::mutex> dispatch(submit_);
        {
            std::lock_guard<std::mutex> lock(state_);
            range_=range;
            body_=&body;
            failures_.fill(nullptr);
            pending_=lanes-1;
            ++generation_;
        }
        ready_.notify_all();
        execute(0,body,chunk(0));
        std::unique_lock<std::mutex> lock(state_);
        done_.wait(lock,[&] { return pending_==0; });
        for(const auto& exc:failures_) if(exc) std::rethrow_exception(exc);
    }
};
}

extern "C" void nps_set_fixed_affine_scope(bool enabled) noexcept {
    fixed_affine_scope=enabled;
}

extern "C" unsigned long nps_fixed_gmc_calls(bool affine) noexcept {
    return (affine ? fixed_affine_calls : fixed_lk_calls).load(std::memory_order_relaxed);
}
