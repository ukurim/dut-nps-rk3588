#pragma once

#include <condition_variable>
#include <future>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

struct ResidualJob {
    std::future<void> result;
    ~ResidualJob() { if(result.valid()) result.wait(); }
};

class ResidualWorker {
public:
    explicit ResidualWorker(int cpu) {
        std::promise<int> startup;
        auto status=startup.get_future();
        worker_=std::thread([this,cpu,startup=std::move(startup)]() mutable {
            pthread_setname_np(pthread_self(),"nps-residual");
            const int error=bind(cpu);
            startup.set_value(error);
            if(!error) run();
        });
        const int error=status.get();
        if(error) {
            worker_.join();
            throw std::system_error(error,std::generic_category(),"set NPS residual CPU affinity");
        }
    }

    ~ResidualWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_=true;
        }
        wake_.notify_one();
        worker_.join();
    }

    template<class Job>
    std::future<void> submit(Job&& job) {
        std::packaged_task<void()> task(std::forward<Job>(job));
        auto result=task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(pending_.valid()) throw std::logic_error("NPS residual slot is occupied");
            pending_=std::move(task);
        }
        wake_.notify_one();
        return result;
    }

private:
    static int bind(int cpu) {
        if(cpu<0) return 0;
        cpu_set_t cpus;
        CPU_ZERO(&cpus);
        CPU_SET(cpu,&cpus);
        return pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus);
    }

    void run() {
        for(;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock,[&] {return stopping_ || pending_.valid();});
                if(!pending_.valid()) return;
                task=std::move(pending_);
            }
            task();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::packaged_task<void()> pending_;
    bool stopping_=false;
    std::thread worker_;
};
