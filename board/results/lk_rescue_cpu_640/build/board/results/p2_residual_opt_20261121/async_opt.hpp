// Keep the two luma inputs alive until the residual worker has finished reading them.
class ResidualWorker {
public:
    struct Job {
        std::shared_ptr<HalfNv12> current, previous;
        std::shared_ptr<Frame> frame;
        Shape shape;
        LkResult affine;
    };

    ResidualWorker(bool checks,bool affine)
        :check_outputs_(checks),residual_(affine),thread_([this] {run();}) {}

    ~ResidualWorker() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stop_=true;
        }
        wake_.notify_one();
        thread_.join();
    }

    void submit(Job job) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(std::move(job));
        }
        wake_.notify_one();
    }

private:
    void run() {
        while(true) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock,[this]{return stop_||!queue_.empty();});
                if(queue_.empty()) return;
                job=std::move(queue_.front());
                queue_.pop_front();
            }
            try {
                job.frame->residual_worker_began=Clock::now();
                const cv::Mat previous=job.previous?job.previous->view():cv::Mat{};
                residual_.step_half(job.current->view(),previous,job.shape,job.affine);
                job.frame->residual=residual_.times();
                if(check_outputs_) job.frame->residual_hash=hash_plane(residual_.plane());
                auto plane=residual_.plane().clone();
                if(check_outputs_) job.frame->residual_snapshot=plane;
                job.frame->residual_ready=Clock::now();
                job.frame->ready.set_value(std::move(plane));
            } catch (...) {
                job.frame->ready.set_exception(std::current_exception());
            }
        }
    }

    const bool check_outputs_;
    ResidualPath residual_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Job> queue_;
    bool stop_=false;
    std::thread thread_;
};

class ConcurrentMotion {
public:
    ConcurrentMotion(bool checks,bool pyramid,bool affine)
        :lk_(true,pyramid),residual_(checks,affine) {
        for(auto& slot:buffers_) slot=std::make_shared<HalfNv12>();
    }

    void process(GstBuffer* buffer,const Shape& shape,const std::shared_ptr<Frame>& frame) {
        bool sent=false;
        try {
            frame->job_start=Clock::now();
            const auto free=std::find_if(buffers_.begin(),buffers_.end(),
                                         [](const auto& slot){return slot.use_count()==1;});
            ensure(free!=buffers_.end(),"all luma buffers are still in use");
            const auto current=*free;
            current->release();
            const auto image=current->capture(buffer,shape);
            frame->motion.source_rga=ms(frame->job_start,Clock::now());
            // The same LK state updates in frame order. At the affine callback,
            // only the residual worker can use the two read-only luma images.
            lk_.step(image,frame->motion,true,[&](const LkResult& affine) {
                frame->affine_ready=Clock::now();
                residual_.submit({current,previous_,frame,shape,affine});
                sent=true;
            });
            previous_=current;
            frame->job_end=Clock::now();
        } catch (...) {
            if(!sent) frame->ready.set_exception(std::current_exception());
            throw;
        }
    }

private:
    ScheduledLk lk_;
    std::array<std::shared_ptr<HalfNv12>,6> buffers_;
    std::shared_ptr<HalfNv12> previous_;
    ResidualWorker residual_;
};
