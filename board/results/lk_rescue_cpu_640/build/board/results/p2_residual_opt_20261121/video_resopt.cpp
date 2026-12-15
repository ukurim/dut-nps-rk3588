#include "schedule_opt.hpp"
#include <deque>

namespace {
#include "async_opt.hpp"

struct InferenceJob {
    std::shared_ptr<Frame> frame;
    std::shared_ptr<GstBuffer> input;
    Shape shape;
    bool bt709;
    std::future<cv::Mat> residual;
};

class InferencePool {
public:
    InferencePool(const char* prefix,const char* suffix,size_t slots,bool check_outputs,bool independent)
        : count_(slots),check_outputs_(check_outputs),independent_(independent) {
        ensure(count_>0 && count_<=slots_.size(),"invalid inference slot count");
        for(size_t i=0;i<count_;++i)
            slots_[i].detector=std::make_unique<Detector>(
                prefix,1<<prefix_core(i),true,suffix,1<<suffix_core(i));
        try {
            for(size_t i=0;i<count_;++i) slots_[i].thread=std::thread([this,i] {worker(i);});
        } catch (...) {
            stop();
            throw;
        }
    }

    ~InferencePool() {stop();}

    size_t prefix_core(size_t slot) const {return independent_?slot:slot%2;}
    size_t suffix_core(size_t slot) const {return independent_?slot:2;}

    size_t available_slot() {
        std::unique_lock<std::mutex> lock(state_);
        wake_.wait(lock,[this] {
            return error_||std::any_of(slots_.begin(),slots_.begin()+count_,
                                       [](const Slot& slot){return !slot.busy;});
        });
        if(error_) std::rethrow_exception(error_);
        size_t selected=next_;
        while(slots_[selected].busy) selected=(selected+1)%count_;
        next_=(selected+1)%count_;
        return selected;
    }

    void submit(size_t slot,InferenceJob job) {
        auto pending=std::make_unique<InferenceJob>(std::move(job));
        {
            const std::lock_guard<std::mutex> lock(state_);
            ensure(!slots_[slot].busy,"inference slot has outstanding frame");
            slots_[slot].job=std::move(pending);
            slots_[slot].busy=true;
        }
        wake_.notify_all();
    }

    void drain() {
        std::unique_lock<std::mutex> lock(state_);
        wake_.wait(lock,[this] {
            return std::none_of(slots_.begin(),slots_.end(),[](const Slot& slot){return slot.busy;});
        });
        if(error_) std::rethrow_exception(error_);
    }

private:
    struct Slot {
        std::unique_ptr<Detector> detector;
        std::unique_ptr<InferenceJob> job;
        std::thread thread;
        bool busy=false;
    };

    void stop() {
        {
            const std::lock_guard<std::mutex> lock(state_);
            stopping_=true;
        }
        wake_.notify_all();
        for(auto& slot:slots_)
            if(slot.thread.joinable()) slot.thread.join();
    }

    void worker(size_t index) {
        auto& slot=slots_[index];
        std::vector<Detection> detections;
        while(true) {
            std::unique_ptr<InferenceJob> work;
            {
                std::unique_lock<std::mutex> lock(state_);
                wake_.wait(lock,[&] {return stopping_||slot.job;});
                if(!slot.job) return;
                work=std::move(slot.job);
            }
            std::exception_ptr fault;
            try {
                run(*slot.detector,*work,detections,cores_[prefix_core(index)],cores_[suffix_core(index)]);
            } catch (...) {
                fault=std::current_exception();
            }
            {
                const std::lock_guard<std::mutex> lock(state_);
                if(fault&&!error_) error_=fault;
                work->frame->detector_idle=Clock::now();
                slot.busy=false;
            }
            wake_.notify_all();
        }
    }

    void run(Detector& detector,InferenceJob& job,std::vector<Detection>& detections,
             std::mutex& prefix_core,std::mutex& suffix_core) {
        auto& frame=*job.frame;
        frame.prep_start=Clock::now();
        detector.prepare_dma(job.input.get(),job.shape,job.bt709);
        frame.prepared=Clock::now();
        {
            const std::lock_guard<std::mutex> lock(prefix_core);
            frame.prefix_begin=Clock::now();
            detector.infer();
            frame.front_ready=Clock::now();
        }
        const auto plane=job.residual.get();
        frame.both_ready=Clock::now();
        detector.prepare_suffix(plane);
        frame.bridged=Clock::now();
        {
            const std::lock_guard<std::mutex> lock(suffix_core);
            frame.suffix_begin=Clock::now();
            detector.infer_suffix();
            frame.inferred=Clock::now();
        }
        detector.sync_outputs(DMA_BUF_SYNC_START);
        detections.clear();
        frame.detection=detector.detect(job.shape,detections);
        detector.sync_outputs(DMA_BUF_SYNC_END);
        {
            const std::lock_guard<std::mutex> lock(publication_);
            frame.accepted=latest_==GST_CLOCK_TIME_NONE||frame.pts>latest_;
            if(frame.accepted) latest_=frame.pts;
            frame.published=Clock::now();
        }
        if(check_outputs_) frame.p2_hash=detector.suffix_checksum();
    }

    std::array<Slot,3> slots_;
    std::array<std::mutex,3> cores_;
    const size_t count_;
    const bool check_outputs_,independent_;
    std::mutex state_,publication_;
    std::condition_variable wake_;
    bool stopping_=false;
    size_t next_=0;
    std::exception_ptr error_;
    GstClockTime latest_=GST_CLOCK_TIME_NONE;
};

struct InputFrame {
    std::unique_ptr<GstSample,decltype(&gst_sample_unref)> sample{nullptr,gst_sample_unref};
    Point pulled{},call_started{};
    GstClockTime pts=GST_CLOCK_TIME_NONE;
    std::array<Point,3> timestamps{};
};

InputFrame take_fresh(Pipeline& pipeline,GstClockTime end,double max_age,
                      std::vector<std::pair<GstClockTime,double>>& rejected) {
    InputFrame input;
    while(true) {
        input.call_started=Clock::now();
        input.sample.reset(gst_app_sink_try_pull_sample(pipeline.sink,3*GST_SECOND));
        ensure(bool(input.sample),"MPP appsink timed out");
        input.pulled=Clock::now();
        input.pts=GST_BUFFER_PTS(gst_sample_get_buffer(input.sample.get()));
        ensure(GST_CLOCK_TIME_IS_VALID(input.pts),"invalid PTS");
        if(input.pts>=end) return {};
        input.timestamps=pipeline.timings(input.pts);
        const double age=ms(input.timestamps[1],input.pulled);
        if(max_age==0 || age<=max_age) return input;
        if(input.pts>=GST_SECOND) rejected.emplace_back(input.pts,age);
        input.sample.reset();
    }
}

int run_parallel(const char* prefix,const char* suffix,const char* video,int duration,
                 const char* output,bool live,bool cache_pyramid,bool affine_warp) {
    const double max_age=live?12:0;
    const auto end=GstClockTime(duration)*GST_SECOND;
    cv::setNumThreads(4);
    std::cerr << "OpenCV threads=" << cv::getNumThreads() << " async residual=1, max_age_ms=" << max_age << '\n';
    gst_init(nullptr,nullptr);
    std::cerr << "cache_pyramid=" << cache_pyramid << " affine_warp=" << affine_warp << '\n';
    ConcurrentMotion motion(!live,cache_pyramid,affine_warp);
    FrameCounter input{end}, decoded{end};
    Pipeline pipeline;
    InferencePool pool(prefix,suffix,3,!live,true);
    pipeline.open(video,true,live);
    add_counters(pipeline,input,decoded);
    std::vector<std::shared_ptr<Frame>> frames;
    frames.reserve(800);
    GstClockTime previous_pts=GST_CLOCK_TIME_NONE;
    std::vector<std::pair<GstClockTime,double>> rejected;
    rejected.reserve(800);
    while(true) {
        const auto wait_start=Clock::now();
        const auto slot=pool.available_slot();
        const auto pull_start=Clock::now();
        const auto input_frame=take_fresh(pipeline,end,max_age,rejected);
        if(!input_frame.sample) break;
        const auto& timestamps=input_frame.timestamps;
        const auto pulled=input_frame.pulled;
        const auto pts=input_frame.pts;
        auto* buffer=gst_sample_get_buffer(input_frame.sample.get());
        GstVideoInfo info{};
        ensure(gst_video_info_from_caps(&info,gst_sample_get_caps(input_frame.sample.get())),"parse video caps");
        const auto shape=letterbox(GST_VIDEO_INFO_WIDTH(&info),GST_VIDEO_INFO_HEIGHT(&info));
        const bool bt709=info.colorimetry.matrix==GST_VIDEO_COLOR_MATRIX_BT709;
        auto frame=std::make_shared<Frame>();
        frame->pts=pts;
        frame->previous_pts=previous_pts;
        frame->mpp_in=timestamps[0];
        frame->decoded=timestamps[1];
        frame->pulled=pulled;
        frame->slot_wait_ms=ms(wait_start,pull_start);
        frame->pull_call_ms=ms(input_frame.call_started,pulled);
        frame->take_fresh_ms=ms(pull_start,pulled);
        frame->prefix_mask=1<<pool.prefix_core(slot);
        frame->suffix_mask=1<<pool.suffix_core(slot);
        std::shared_ptr<GstBuffer> held(gst_buffer_ref(buffer),gst_buffer_unref);
        pool.submit(slot,{frame,held,shape,bt709,frame->ready.get_future()});
        motion.process(buffer,shape,frame);
        if(pts>=GST_SECOND) frames.push_back(std::move(frame));
        previous_pts=pts;
    }
    pool.drain();
    save_trace(output,frames);
    if(!live) {
        std::ofstream residuals(std::string(output)+".residuals",std::ios::binary);
        for(const auto& frame:frames) {
            const auto& plane=frame->residual_snapshot;
            ensure(plane.isContinuous() && plane.rows==160 && plane.cols==160,"invalid residual check plane");
            residuals.write(reinterpret_cast<const char*>(plane.data),plane.total());
        }
        ensure(bool(residuals),"write residual check planes");
    }
    std::ofstream rejected_trace(std::string(output)+".rejected");
    ensure(bool(rejected_trace),"open rejected frame trace");
    rejected_trace << "pts_ns,age_ms\n" << std::setprecision(17);
    for(const auto& [pts,age]:rejected) rejected_trace << pts << ',' << age << '\n';
    ensure(bool(rejected_trace),"write rejected frame trace");
    const auto published=std::count_if(frames.begin(),frames.end(),[](const auto& f){return f->accepted;});
    std::cerr << "frame_counts mpp_in=" << input.count << " decoded=" << decoded.count
              << " published=" << published << " taken=" << frames.size()
              << " rejected_by_age=" << rejected.size() << '\n';
    return 0;
}
} // namespace

int main(int argc,char** argv) {
    try {
        ensure(argc==8,"usage: video_resopt PREFIX SUFFIX VIDEO live|fixed END OUT base|pyr|aff|both");
        const std::string pace=argv[4], mode=argv[7];
        ensure(pace=="live"||pace=="fixed","invalid pacing");
        ensure(mode=="base"||mode=="pyr"||mode=="aff"||mode=="both","invalid mode");
        const int duration=std::stoi(argv[5]);
        ensure(duration>=3,"invalid duration");
        return run_parallel(argv[1],argv[2],argv[3],duration,argv[6],pace=="live",
                            mode=="pyr"||mode=="both",mode=="aff"||mode=="both");
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
