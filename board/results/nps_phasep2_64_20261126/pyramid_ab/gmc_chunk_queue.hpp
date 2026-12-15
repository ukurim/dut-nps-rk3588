#pragma once

#include <array>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace {
thread_local bool fixed_affine_scope=false;
std::atomic<unsigned long> fixed_lk_calls{0}, fixed_affine_calls{0};

// Use sleeping persistent workers, but let any available thread take the next chunk.
// A frame finishes when its chunks finish, irrespective of how many helpers woke up.
class FixedGmcWorkers {
    static constexpr int chunks=16;
    std::array<std::thread,3> helpers_;
    std::mutex submit_, state_;
    std::condition_variable work_, done_;
    unsigned long generation_=0;
    cv::Range range_;
    const cv::ParallelLoopBody* body_=nullptr;
    std::exception_ptr failure_;
    int next_=0, remaining_=0;
    bool stopping_=false;

    void execute_next(std::unique_lock<std::mutex>& lock) {
        const int index=next_++;
        const cv::Range part(range_.start+range_.size()*index/chunks,
                             range_.start+range_.size()*(index+1)/chunks);
        const auto* body=body_;
        lock.unlock();
        std::exception_ptr error;
        try { if(!part.empty()) (*body)(part); }
        catch(...) { error=std::current_exception(); }
        lock.lock();
        if(error && !failure_) failure_=error;
        if(--remaining_==0) done_.notify_one();
    }
    void helper() {
        unsigned long seen=0;
        std::unique_lock<std::mutex> lock(state_);
        for(;;) {
            work_.wait(lock,[&] { return stopping_ || generation_!=seen; });
            if(stopping_) return;
            seen=generation_;
            while(generation_==seen && next_<chunks) execute_next(lock);
        }
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lock(state_);
            stopping_=true;
        }
        work_.notify_all();
        for(auto& helper:helpers_) if(helper.joinable()) helper.join();
    }
public:
    FixedGmcWorkers() {
        try {
            for(auto& helper:helpers_) helper=std::thread([this] { this->helper(); });
        } catch(...) { stop(); throw; }
    }
    ~FixedGmcWorkers() { stop(); }
    void run(cv::Range range,const cv::ParallelLoopBody& body) {
        if(range.size()<chunks) {
            if(!range.empty()) body(range);
            return;
        }
        std::lock_guard<std::mutex> dispatch(submit_);
        std::unique_lock<std::mutex> lock(state_);
        range_=range;
        body_=&body;
        failure_=nullptr;
        next_=0;
        remaining_=chunks;
        ++generation_;
        work_.notify_all();
        while(next_<chunks) execute_next(lock);
        done_.wait(lock,[&] { return remaining_==0; });
        if(failure_) std::rethrow_exception(failure_);
    }
};
}

extern "C" void nps_set_fixed_affine_scope(bool enabled) noexcept {
    fixed_affine_scope=enabled;
}

extern "C" unsigned long nps_fixed_gmc_calls(bool affine) noexcept {
    return (affine ? fixed_affine_calls : fixed_lk_calls).load(std::memory_order_relaxed);
}
