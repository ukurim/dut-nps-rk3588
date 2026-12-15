#define main previous_video_r0_main
#include "../r0_single_int8_20261121/video_r0.cpp"
#undef main
#include "aerial/bot_sort.hpp"
#include <condition_variable>
#include <future>
#include <optional>
#include <thread>
#include <unordered_map>

namespace {
using Box=Refiner::Box;
using Id=std::int64_t;

struct Candidate {
    Id id;
    Detection detection;
};
struct FineBox {
    Id id;
    int frame;
    Box coarse;
    Box fine;
};
struct Completed {
    std::vector<FineBox> boxes;
    int frame;
    double queue_ms, prep_ms, inference_ms, worker_ms;
};
struct Job {
    std::shared_ptr<GstBuffer> buffer;
    Shape shape;
    bool bt709;
    int frame;
    std::vector<Candidate> candidates;
    Point submitted;
    std::promise<Completed> reply;
};

class RefineWorker {
public:
    explicit RefineWorker(const char* model) {
        std::promise<void> started;
        auto result=started.get_future();
        worker_=std::thread([this,model,ready=std::move(started)]() mutable {
            std::unique_ptr<SingleOrt> ort;
            try {
                ort=std::make_unique<SingleOrt>(model,4);
                ready.set_value();
            } catch (...) {
                ready.set_exception(std::current_exception());
                return;
            }
            run(*ort);
        });
        try {result.get();} catch (...) {worker_.join(); throw;}
    }
    ~RefineWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_=true;
        }
        wake_.notify_one();
        worker_.join();
    }
    std::optional<std::future<Completed>> submit(GstBuffer* buffer,const Shape& shape,bool bt709,int frame,
                                                 std::vector<Candidate> candidates) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(pending_) return std::nullopt;
        pending_.emplace(Job{std::shared_ptr<GstBuffer>(gst_buffer_ref(buffer),gst_buffer_unref),
                             shape,bt709,frame,std::move(candidates),Clock::now(),{}});
        auto reply=pending_->reply.get_future();
        wake_.notify_one();
        return reply;
    }
private:
    void run(SingleOrt& ort) {
        OriginalRgb original;
        SingleGeometry geometry;
        std::vector<Detection> detections;
        std::vector<float> pixels,roi,geo;
        std::vector<Box> offsets;
        while(true) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock,[this] {return pending_ || stop_;});
                if(!pending_) return;
                job=std::move(*pending_);
                pending_.reset();
            }
            try {
                const auto begin=Clock::now();
                const int n=job.candidates.size();
                detections.clear();
                for(const auto& row:job.candidates) detections.push_back(row.detection);
                pixels.resize(size_t(n)*Refiner::patch_size);
                roi.resize(n*4); geo.resize(n*4); offsets.resize(n);
                const auto& image=original.convert(job.buffer.get(),job.shape,job.bt709,envelope(detections,n,job.shape));
                for(int i=0;i<n;++i) {
                    geometry.prepare(image,detections[i].box,pixels.data()+i*Refiner::patch_size,
                                     roi.data()+4*i,geo.data()+4*i);
                }
                original.end_cpu_access();
                job.buffer.reset();
                const auto packed=Clock::now();
                Refiner::Timing timing{};
                ort.run(pixels.data(),roi.data(),geo.data(),n,offsets,timing);
                Completed result{{},job.frame,ms(job.submitted,begin),ms(begin,packed),timing.run_ms,0};
                result.boxes.reserve(n);
                for(int i=0;i<n;++i) {
                    const auto& raw=job.candidates[i].detection.box;
                    auto box=R0Geometry::decode(raw,offsets[i],job.shape.width,job.shape.height);
                    ensure(std::all_of(box.begin(),box.end(),[](float x) {return std::isfinite(x);}),"nonfinite R0 result");
                    result.boxes.push_back({job.candidates[i].id,job.frame,raw,box});
                }
                result.worker_ms=ms(begin,Clock::now());
                job.reply.set_value(std::move(result));
            } catch (...) {
                job.reply.set_exception(std::current_exception());
            }
        }
    }
    std::mutex mutex_;
    std::condition_variable wake_;
    std::optional<Job> pending_;
    bool stop_=false;
    std::thread worker_;
};

struct TrackState {
    int first=-1,last=-2;
    std::optional<FineBox> anchor;
};
Box carried(const Box& coarse,const FineBox& anchor,const Shape& shape) {
    const float dx=(coarse[0]+coarse[2]-anchor.coarse[0]-anchor.coarse[2])*.5f;
    const float dy=(coarse[1]+coarse[3]-anchor.coarse[1]-anchor.coarse[3])*.5f;
    const auto shift=[](float lo,float hi,float delta,float bound) {
        // Clamp the translation to keep size stable at the frame border.
        return std::clamp(delta,-lo,bound-hi);
    };
    const auto x=shift(anchor.fine[0],anchor.fine[2],dx,float(shape.width));
    const auto y=shift(anchor.fine[1],anchor.fine[3],dy,float(shape.height));
    return {anchor.fine[0]+x,anchor.fine[1]+y,anchor.fine[2]+x,anchor.fine[3]+y};
}
}

int main(int argc,char** argv) {
    try {
        ensure(argc==8,"usage: cadence G0 R0 VIDEO SECONDS coarse|sync_all|sync_alt|async_all|async_alt fixed|live OUT");
        const auto duration=std::stoi(argv[4]);
        const std::string mode=argv[5],pace=argv[6],stem=argv[7];
        const bool async=mode=="async_all"||mode=="async_alt";
        const bool alternate=mode=="sync_alt"||mode=="async_alt";
        const bool coarse_only=mode=="coarse";
        ensure(async||coarse_only||mode=="sync_all"||mode=="sync_alt","invalid cadence mode");
        ensure(pace=="fixed"||pace=="live","invalid pacing mode");
        gst_init(nullptr,nullptr);
        cv::setNumThreads(2);
        Detector detector(argv[1],7,true);
        std::unique_ptr<RefineWorker> worker;
        if(!coarse_only) worker=std::make_unique<RefineWorker>(argv[2]);
        aerial::TrackerConfig config;
        config.low_thresh=.005f;
        config.high_thresh=.04999f;
        config.new_track_thresh=.05f;
        config.match_thresh=.98f;
        config.gmc_method="none";
        aerial::BotSort tracker(config);
        Pipeline pipe;
        // Keep 30 Hz source timestamps in both modes. The fixed quality pass protects every frame.
        pipe.open(argv[3],true,true);
        if(pace=="fixed") gst_app_sink_set_drop(pipe.sink,false);
        std::ofstream trace(stem+".csv"),boxes(stem+".boxes"),tasks(stem+".tasks");
        ensure(bool(trace)&&bool(boxes)&&bool(tasks),"open cadence traces");
        trace<<"pts_ns,frame,decoded_to_pull_ms,g0_ready_ms,association_ms,r0_wait_ms,publish_ms,"
               "detections,eligible,due,queued,candidates_rejected,carried,fresh,coarse_without_anchor\n";
        boxes<<"pts_ns,frame,track_id,source,anchor_frame,x1,y1,x2,y2,score\n"<<std::setprecision(9);
        tasks<<"frame,candidates,queue_ms,prep_ms,inference_ms,worker_ms\n"<<std::setprecision(9);
        std::unordered_map<Id,TrackState> state;
        std::vector<std::future<Completed>> outstanding;
        std::vector<Detection> raw;
        GstClockTime last_pts=GST_CLOCK_TIME_NONE;
        auto collect=[&](Completed result) {
            tasks<<result.frame<<','<<result.boxes.size()<<','<<result.queue_ms<<','<<result.prep_ms<<','
                 <<result.inference_ms<<','<<result.worker_ms<<'\n';
            for(const auto& box:result.boxes) {
                auto it=state.find(box.id);
                if(it==state.end()) continue;
                auto& s=it->second;
                if(box.frame>=s.first && (!s.anchor || box.frame>s.anchor->frame)) s.anchor=box;
            }
        };
        for(;;) {
            std::unique_ptr<GstSample,decltype(&gst_sample_unref)> sample(gst_app_sink_try_pull_sample(pipe.sink,3*GST_SECOND),gst_sample_unref);
            ensure(bool(sample),"cadence input timed out");
            const auto pulled=Clock::now();
            auto* buffer=gst_sample_get_buffer(sample.get());
            const auto pts=GST_BUFFER_PTS(buffer);
            ensure(GST_CLOCK_TIME_IS_VALID(pts) && (last_pts==GST_CLOCK_TIME_NONE||pts>last_pts),"invalid cadence PTS");
            last_pts=pts;
            if(pts>=GstClockTime(duration)*GST_SECOND) break;
            const int frame=int(std::llround(double(pts)*30/GST_SECOND))+1;
            const auto moments=pipe.timings(pts);
            GstVideoInfo info{};
            ensure(gst_video_info_from_caps(&info,gst_sample_get_caps(sample.get())),"parse cadence caps");
            const auto shape=letterbox(GST_VIDEO_INFO_WIDTH(&info),GST_VIDEO_INFO_HEIGHT(&info));
            const bool bt709=info.colorimetry.matrix==GST_VIDEO_COLOR_MATRIX_BT709;
            detector.prepare_dma(buffer,shape,bt709);
            detector.infer();
            detector.sync_outputs(DMA_BUF_SYNC_START);
            raw.clear(); detector.detect(shape,raw);
            detector.sync_outputs(DMA_BUF_SYNC_END);
            const auto detection_ready=Clock::now();
            std::vector<aerial::Detection> input;
            input.reserve(raw.size());
            for(const auto& row:raw) {
                input.push_back({cv::Rect2f(row.box[0],row.box[1],row.box[2]-row.box[0],row.box[3]-row.box[1]),row.score,0});
            }
            const auto tracks=tracker.update(input,{},double(pts)/GST_SECOND);
            const auto association_ready=Clock::now();
            std::vector<Id> ids(raw.size());
            for(const auto& track:tracks) {
                if(!track.detection_updated || track.source_row<0) continue;
                ensure(size_t(track.source_row)<raw.size()&&!ids[track.source_row],"invalid BoT-SORT source row");
                ids[track.source_row]=track.track_id;
            }
            for(auto it=outstanding.begin();it!=outstanding.end();) {
                if(it->wait_for(std::chrono::seconds(0))==std::future_status::ready) {
                    collect(it->get());
                    it=outstanding.erase(it);
                } else ++it;
            }
            std::vector<Candidate> selected;
            int eligible=0;
            for(size_t i=0;i<raw.size();++i) {
                if(!ids[i]||raw[i].score<.05f) continue;
                ++eligible;
                auto& track=state[ids[i]];
                if(track.last!=frame-1) {track.first=frame;track.anchor.reset();}
                track.last=frame;
                if(!coarse_only && (!alternate || (frame-track.first)%2==0) && selected.size()<64)
                    selected.push_back({ids[i],raw[i]});
            }
            for(auto it=state.begin();it!=state.end();) {
                if(it->second.last<frame-30) it=state.erase(it);
                else ++it;
            }
            const int due=selected.size();
            int queued=0;
            double wait=0;
            if(!async && due) {
                const auto begin=Clock::now();
                auto task=worker->submit(buffer,shape,bt709,frame,std::move(selected));
                ensure(task.has_value(),"synchronous R0 queue busy");
                collect(task->get());
                wait=ms(begin,Clock::now());
                queued=due;
            }
            struct Published {Box box;int anchor;char source;};
            std::vector<Published> published;
            published.reserve(raw.size());
            int transported=0,fresh=0,fallback=0;
            for(size_t i=0;i<raw.size();++i) {
                const auto it=state.find(ids[i]);
                if(it!=state.end() && it->second.last==frame && it->second.anchor && frame-it->second.anchor->frame<=2) {
                    const auto& a=*it->second.anchor;
                    if(a.frame==frame) {published.push_back({a.fine,a.frame,'R'});++fresh;}
                    else {published.push_back({carried(raw[i].box,a,shape),a.frame,'T'});++transported;}
                } else {
                    published.push_back({raw[i].box,0,'C'});
                    fallback+=ids[i]!=0 && raw[i].score>=.05f;
                }
            }
            const auto emitted=Clock::now();
            if(async && due) {
                auto task=worker->submit(buffer,shape,bt709,frame,std::move(selected));
                if(task) {outstanding.push_back(std::move(*task));queued=due;}
            }
            trace<<pts<<','<<frame<<','<<ms(moments[1],pulled)<<','<<ms(moments[0],detection_ready)<<','
                 <<ms(detection_ready,association_ready)<<','<<wait<<','<<ms(moments[0],emitted)<<','<<raw.size()<<','
                 <<eligible<<','<<due<<','<<queued<<','<<due-queued<<','<<transported<<','<<fresh<<','<<fallback<<'\n';
            for(size_t i=0;i<raw.size();++i) {
                const auto& p=published[i];
                boxes<<pts<<','<<frame<<','<<ids[i]<<','<<p.source<<','<<p.anchor;
                for(const auto v:p.box) boxes<<','<<v;
                boxes<<','<<raw[i].score<<'\n';
            }
        }
        for(auto& task:outstanding) collect(task.get());
        ensure(bool(trace)&&bool(boxes)&&bool(tasks),"write cadence traces");
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
