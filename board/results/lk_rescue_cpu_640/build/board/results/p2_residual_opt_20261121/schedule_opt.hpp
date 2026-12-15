#define main previous_video_split_main
#include "split_opt.hpp"
#undef main

#include <atomic>
#include "scheduled_lk_opt.hpp"

namespace {
struct Frame {
    GstClockTime pts{}, previous_pts{};
    Point mpp_in, decoded, pulled, job_start, affine_ready, residual_ready;
    Point prep_start, prepared, front_ready, both_ready, bridged, inferred, published, job_end;
    LkResult motion;
    ResidualTimes residual;
    cv::Mat residual_snapshot;
    Point residual_worker_began{};
    std::promise<cv::Mat> ready;
    Detections detection{};
    uint64_t residual_hash=0, p2_hash=0;
    int prefix_mask=7, suffix_mask=7;
    double slot_wait_ms=0,pull_call_ms=0,take_fresh_ms=0;
    Point prefix_begin{},suffix_begin{},detector_idle{};
    bool accepted=true;
};

uint64_t hash_plane(const cv::Mat& image) {
    uint64_t hash=14695981039346656037ULL;
    for(int y=0;y<image.rows;++y) {
        const auto* row=image.ptr<uint8_t>(y);
        for(int x=0;x<image.cols;++x) {
            hash^=row[x];
            hash*=1099511628211ULL;
        }
    }
    return hash;
}

class ScheduledMotion {
public:
    ScheduledMotion(bool defer,bool check_outputs,bool own_residual=false)
        :defer_(defer),check_outputs_(check_outputs),own_residual_(own_residual) {}

    LkResult process(GstBuffer* buffer,const Shape& shape,Frame& frame) {
        bool delivered=false;
        try {
            if(failure_) std::rethrow_exception(failure_);
            frame.job_start=Clock::now();
            slot_=1-slot_;
            auto& previous=yuv_[1-slot_];
            const auto current=yuv_[slot_].capture(buffer,shape);
            frame.motion.source_rga=ms(frame.job_start,Clock::now());
            const auto prepare=[&](const LkResult& motion) {
                residual_.step_half(current,previous.view(),shape,motion);
                frame.residual=residual_.times();
                frame.residual_ready=residual_.ready();
                if(check_outputs_) frame.residual_hash=hash_plane(residual_.plane());
            };
            const auto publish=[&] {
                frame.ready.set_value(own_residual_?residual_.plane().clone():residual_.plane());
                delivered=true;
            };
            lk_.step(current,frame.motion,defer_,[&](const LkResult& affine) {
                frame.affine_ready=Clock::now();
                if(defer_) {
                    prepare(affine);
                    publish();
                }
            });
            if(!defer_) prepare(frame.motion);
            previous.release();
            frame.job_end=Clock::now();
            if(!defer_) publish();
            return frame.motion;
        } catch (...) {
            failure_=std::current_exception();
            if(!delivered) frame.ready.set_exception(failure_);
            throw;
        }
    }

private:
    const bool defer_,check_outputs_,own_residual_;
    ScheduledLk lk_{true};
    ResidualPath residual_;
    std::array<HalfNv12,2> yuv_;
    int slot_=0;
    std::exception_ptr failure_;
};

struct FrameCounter {
    GstClockTime end{};
    std::atomic<unsigned> count{0};
};

GstPadProbeReturn count_frames(GstPad*,GstPadProbeInfo* info,gpointer opaque) {
    const auto* buffer=GST_PAD_PROBE_INFO_BUFFER(info);
    auto& count=*static_cast<FrameCounter*>(opaque);
    if(buffer && GST_BUFFER_PTS_IS_VALID(buffer)) {
        const auto pts=GST_BUFFER_PTS(buffer);
        if(pts>=GST_SECOND && pts<count.end) count.count.fetch_add(1,std::memory_order_relaxed);
    }
    return GST_PAD_PROBE_OK;
}

void add_counters(const Pipeline& pipeline,FrameCounter& input,FrameCounter& decoded) {
    auto* decoder=gst_bin_get_by_name(GST_BIN(pipeline.pipe),"decoder");
    ensure(decoder,"find MPP decoder for frame counts");
    auto* sink=gst_element_get_static_pad(decoder,"sink");
    auto* src=gst_element_get_static_pad(decoder,"src");
    gst_pad_add_probe(sink,GST_PAD_PROBE_TYPE_BUFFER,count_frames,&input,nullptr);
    gst_pad_add_probe(src,GST_PAD_PROBE_TYPE_BUFFER,count_frames,&decoded,nullptr);
    gst_object_unref(sink);
    gst_object_unref(src);
    gst_object_unref(decoder);
}

void save_trace(const char* path,const std::vector<std::shared_ptr<Frame>>& frames) {
    const auto ns=[](Point t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    };
    std::ofstream csv(path);
    ensure(bool(csv),"open trace");
    csv << "pts_ns,previous_pts_ns,decode_ms,age_ms,worker_queue_ms,affine_ms,affine_compute_ms,"
           "residual_ready_ms,worker_done_ms,worker_tail_after_boxes_ms,prepare_ms,prefix_ms,"
           "wait_motion_ms,bridge_ms,suffix_ms,post_ms,total_ms,rga_luma_ms,corners_ms,lk_ms,"
           "warp_ms,residual_plane_ms,reused,estimated,previous_corners,current_corners,tracked,inliers,"
           "a00,a01,a02,a10,a11,a12,residual_pixels,residual_hash,p2_hash,boxes,boxes_checksum,"
           "prefix_mask,suffix_mask,slot_wait_ms,prefix_core_wait_ms,suffix_core_wait_ms,prefix_start_ns,prefix_end_ns,"
           "suffix_start_ns,suffix_end_ns,accepted,mpp_out_ns,detector_idle_ns,pull_ns,"
           "pull_call_ms,take_fresh_ms,res_worker_queue_ms,res_worker_total_ms,"
           "res_warp_image_ms,res_warp_mask_ms,res_absdiff_ms,res_apply_mask_ms,res_blur_ms,"
           "res_resize_content_ms,res_resize_p2_ms\n";
    csv << std::setprecision(17);
    for(const auto& f:frames) {
        const auto& m=f->motion;
        csv << f->pts << ',' << f->previous_pts << ',' << ms(f->mpp_in,f->decoded) << ','
            << ms(f->decoded,f->pulled) << ',' << ms(f->pulled,f->job_start) << ','
            << ms(f->pulled,f->affine_ready) << ',' << ms(f->job_start,f->affine_ready) << ','
            << ms(f->pulled,f->residual_ready) << ',' << ms(f->pulled,f->job_end) << ','
            << ms(f->published,f->job_end) << ',' << ms(f->prep_start,f->prepared) << ','
            << ms(f->prepared,f->front_ready) << ',' << ms(f->front_ready,f->both_ready) << ','
            << ms(f->both_ready,f->bridged) << ',' << ms(f->bridged,f->inferred) << ','
            << ms(f->inferred,f->published) << ',' << ms(f->mpp_in,f->published) << ','
            << m.source_rga << ',' << m.corners << ',' << m.lk << ','
            << f->residual.warp_ms << ',' << f->residual.plane_ms << ','
            << m.reused << ',' << m.estimated << ',' << m.previous_corners << ','
            << m.current_corners << ',' << m.tracked << ',' << m.inliers;
        for(const auto value:m.affine) csv << ',' << value;
        csv << ',' << f->residual.nonzero << ',' << f->residual_hash << ',' << f->p2_hash
            << ',' << f->detection.count << ',' << f->detection.checksum;
        const auto prefix_start=f->prefix_begin==Point{}?f->prepared:f->prefix_begin;
        const auto suffix_start=f->suffix_begin==Point{}?f->bridged:f->suffix_begin;
        csv << ',' << f->prefix_mask << ',' << f->suffix_mask << ',' << f->slot_wait_ms
            << ',' << ms(f->prepared,prefix_start) << ',' << ms(f->bridged,suffix_start)
            << ',' << ns(prefix_start) << ',' << ns(f->front_ready)
            << ',' << ns(suffix_start) << ',' << ns(f->inferred) << ',' << f->accepted
            << ',' << ns(f->decoded) << ',' << ns(f->detector_idle) << ',' << ns(f->pulled)
            << ',' << f->pull_call_ms << ',' << f->take_fresh_ms
            << ',' << (f->residual_worker_began==Point{}?0:ms(f->affine_ready,f->residual_worker_began))
            << ',' << (f->residual_worker_began==Point{}?0:ms(f->residual_worker_began,f->residual_ready));
        for(const auto value:f->residual.steps) csv << ',' << value;
        csv << '\n';
    }
    ensure(bool(csv),"write trace");
}
} // namespace

int single_slot_main(int argc,char** argv) {
    try {
        ensure(argc==9,"usage: video_schedule PREFIX SUFFIX VIDEO early|late live|fixed END_SECONDS OUT MASK");
        const std::string order=argv[4], pace=argv[5];
        ensure(order=="early"||order=="late","invalid refresh order");
        ensure(pace=="live"||pace=="fixed","invalid pacing");
        const auto end=GstClockTime(std::stoi(argv[6]))*GST_SECOND;
        ensure(end>=3*GST_SECOND,"need at least two measured seconds");
        const bool live=pace=="live";
        cv::setNumThreads(4);
        gst_init(nullptr,nullptr);
        Detector detector(argv[1],std::stoi(argv[8]),true,argv[2]);
        ScheduledMotion motion(order=="late",!live);
        FrameCounter input{end}, decoded{end};
        Pipeline pipeline;
        pipeline.open(argv[3],true,live);
        add_counters(pipeline,input,decoded);
        MotionWorker worker;
        std::vector<std::future<LkResult>> worker_jobs;
        std::vector<std::shared_ptr<Frame>> frames;
        worker_jobs.reserve(800);
        frames.reserve(800);
        std::vector<Detection> detections;
        detections.reserve(300);
        GstClockTime previous_pts=GST_CLOCK_TIME_NONE;
        while(true) {
            std::unique_ptr<GstSample,decltype(&gst_sample_unref)> sample(
                gst_app_sink_try_pull_sample(pipeline.sink,3*GST_SECOND),gst_sample_unref);
            ensure(bool(sample),"MPP appsink timed out");
            const auto pulled=Clock::now();
            auto* buffer=gst_sample_get_buffer(sample.get());
            const auto pts=GST_BUFFER_PTS(buffer);
            ensure(GST_CLOCK_TIME_IS_VALID(pts),"invalid PTS");
            if(pts>=end) break;
            const auto timestamps=pipeline.timings(pts);
            GstVideoInfo info{};
            ensure(gst_video_info_from_caps(&info,gst_sample_get_caps(sample.get())),"parse video caps");
            const auto shape=letterbox(GST_VIDEO_INFO_WIDTH(&info),GST_VIDEO_INFO_HEIGHT(&info));
            const bool bt709=info.colorimetry.matrix==GST_VIDEO_COLOR_MATRIX_BT709;
            auto frame=std::make_shared<Frame>();
            frame->pts=pts;
            frame->previous_pts=previous_pts;
            frame->mpp_in=timestamps[0];
            frame->decoded=timestamps[1];
            frame->pulled=pulled;
            auto residual=frame->ready.get_future();
            std::shared_ptr<GstBuffer> held(gst_buffer_ref(buffer),gst_buffer_unref);
            worker_jobs.push_back(worker.submit([&motion,held,shape,frame] {
                return motion.process(held.get(),shape,*frame);
            }));
            frame->prep_start=Clock::now();
            detector.prepare_dma(buffer,shape,bt709);
            frame->prepared=Clock::now();
            detector.infer();
            frame->front_ready=Clock::now();
            // The next frame cannot be submitted until this frame has consumed its residual.
            const auto plane=residual.get();
            frame->both_ready=Clock::now();
            detector.prepare_suffix(plane);
            frame->bridged=Clock::now();
            detector.infer_suffix();
            frame->inferred=Clock::now();
            detector.sync_outputs(DMA_BUF_SYNC_START);
            detections.clear();
            frame->detection=detector.detect(shape,detections);
            detector.sync_outputs(DMA_BUF_SYNC_END);
            frame->published=Clock::now();
            if(!live) frame->p2_hash=detector.suffix_checksum();
            frame->detector_idle=Clock::now();
            if(pts>=GST_SECOND) frames.push_back(std::move(frame));
            previous_pts=pts;
        }
        for(auto& job:worker_jobs) job.get();
        save_trace(argv[7],frames);
        std::cerr << "frame_counts mpp_in=" << input.count << " decoded=" << decoded.count
                  << " published=" << frames.size() << '\n';
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
