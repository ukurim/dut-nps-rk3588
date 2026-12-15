#include "../full_mot_arm/frontend.cpp"
#include "../lk_latency_jrtgKGuG/lk.hpp"
#include "../p2_residual_opt_20261121/scheduled_lk_opt.hpp"
#include "../p2_residual_opt_20261121/residual_opt.hpp"
#include "aerial/bot_sort.hpp"
#include <future>

namespace {
#include "../p2_residual_opt_20261121/half_nv12.hpp"

struct MotionTrace {
    int64_t pyramid_end, flow_end, selection_end, affine_ready, residual_start, residual_done, tracker_done;
    int64_t residual_marks[8];
    double corner_ms, reuse_gate_ms;
    int32_t previous_points, tracked_points, inliers, refreshed;
};
int64_t clock_ns(Point p) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(p.time_since_epoch()).count();
}

struct Motion {
    ScheduledLk tracker{true,true};
    ResidualPath residual{true};
    std::array<HalfNv12,2> luma;
    size_t luma_slot=0;
    bool rga_luma=false;
    cv::Mat previous;
    bool concurrent_residual=false;
};
}
extern "C" {
int g0_bind_rga(int fd,int size,RgaHandle** out) {
    return checked([&] {
        ensure(size>=input_bytes,"G0 DMA buffer too small");
        auto dst=std::make_unique<RgaHandle>();
        dst->handle=importbuffer_fd(fd,size);
        ensure(dst->handle,"RGA could not import G0 input");
        *out=dst.release();
    });
}
void g0_unbind_rga(RgaHandle* dst) { delete dst; }
int g0_prepare_rga(Front* f,RgaHandle* dst,int fd,std::uint8_t* pixels) {
    return checked([&] {
        write_rgb_input(gst_sample_get_buffer(f->sample),f->shape,f->bt709,dst->handle,fd,pixels);
    });
}
Motion* motion_open() { return new Motion; }
void motion_skip_corner_grid(Motion* state) { state->tracker.skip_corner_grid(); }
void motion_overlap_corners(Motion* state,int enable) { state->concurrent_residual=enable!=0; }
void motion_kernels(Motion* state,int fast_affine,int fast_area) {
    state->residual.set_kernels(fast_affine!=0,fast_area!=0);
}
void motion_use_rga(Motion* state) { state->rga_luma=true; }
void motion_close(Motion* state) { delete state; }
// Keep the exact MPP sample alive while the motion thread takes its own half-size copy.
GstSample* motion_sample_ref(Front* front) { return gst_sample_ref(front->sample); }
void motion_sample_unref(GstSample* sample) { gst_sample_unref(sample); }

int motion_run_profiled(Motion* state,const unsigned char* rgb,int height,int width,GstSample* sample,
                     double* affine,unsigned char* plane,int64_t* gray_ready,void (*on_ready)(),MotionTrace* trace) {
    return checked([&]{
        cv::Mat half;
        if(sample && state->rga_luma) {
            // The other slot stays mapped until both LK and the residual have finished reading it.
            state->luma_slot=1-state->luma_slot;
            auto& slot=state->luma[state->luma_slot];
            slot.release();
            half=slot.capture(gst_sample_get_buffer(sample),letterbox(width,height));
        } else if(sample) {
            GstVideoInfo info{};
            ensure(gst_video_info_from_caps(&info,gst_sample_get_caps(sample)) &&
                   GST_VIDEO_INFO_FORMAT(&info)==GST_VIDEO_FORMAT_NV12 &&
                   GST_VIDEO_INFO_WIDTH(&info)==width && GST_VIDEO_INFO_HEIGHT(&info)==height,
                   "LK input must be the current NV12 frame");
            auto* buffer=gst_sample_get_buffer(sample);
            auto* mem=gst_buffer_peek_memory(buffer,0);
            ensure(gst_buffer_n_memory(buffer)==1 && gst_is_dmabuf_memory(mem),"expected an MPP DMA-BUF");
            GstVideoFrame frame{};
            ensure(gst_video_frame_map(&frame,&info,buffer,GST_MAP_READ),"map NV12 luma");
            std::unique_ptr<GstVideoFrame,decltype(&gst_video_frame_unmap)> mapped(&frame,gst_video_frame_unmap);
            int fd=gst_dmabuf_memory_get_fd(mem);
            dma_sync(fd,DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
            try {
                auto stride=GST_VIDEO_FRAME_PLANE_STRIDE(&frame,0);
                ensure(stride>=width,"invalid luma stride");
                cv::Mat y(height,width,CV_8UC1,GST_VIDEO_FRAME_PLANE_DATA(&frame,0),stride);
                cv::resize(y,half,{width/2,height/2});
            } catch(...) {
                dma_sync(fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
                throw;
            }
            dma_sync(fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        } else {
            cv::Mat gray;
            cv::cvtColor(cv::Mat(height,width,CV_8UC3,const_cast<unsigned char*>(rgb)),gray,cv::COLOR_RGB2GRAY);
            cv::resize(gray,half,{width/2,height/2});
        }
        *gray_ready=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
        LkResult result;
        LkMilestones lk_marks;
        std::future<void> residual_job;
        state->tracker.step(half,result,true,[&](const LkResult& fit) {
            std::copy_n(fit.affine.data(),6,affine);
            if(trace) trace->affine_ready=clock_ns(Clock::now());
            auto residual=[state,half,previous=state->previous,shape=letterbox(width,height),fit,plane,on_ready,trace] {
                std::array<Point,8> marks;
                if(trace) trace->residual_start=clock_ns(Clock::now());
                state->residual.step_half(half,previous,shape,fit,trace?&marks:nullptr);
                std::copy_n(state->residual.plane().data,160*160,plane);
                if(trace) {
                    std::transform(marks.begin(),marks.end(),trace->residual_marks,clock_ns);
                    trace->residual_done=clock_ns(Clock::now());
                }
                on_ready();
            };
            if(state->concurrent_residual)
                residual_job=std::async(std::launch::async,std::move(residual));
            else
                residual();
        },trace?&lk_marks:nullptr);
        if(trace) {
            trace->tracker_done=clock_ns(Clock::now());
            trace->pyramid_end=clock_ns(lk_marks.pyramid_end);
            trace->flow_end=clock_ns(lk_marks.flow_end);
            trace->selection_end=clock_ns(lk_marks.selection_end);
            trace->corner_ms=result.corners;
            trace->reuse_gate_ms=result.reuse_gate;
            trace->previous_points=result.previous_corners;
            trace->tracked_points=result.tracked;
            trace->inliers=result.inliers;
            trace->refreshed=!result.reused;
        }
        // Both readers of the captured luma pair and the Python callback finish before returning.
        if(residual_job.valid()) residual_job.get();
        state->previous=half;
    });
}
int motion_run_timed(Motion* state,const unsigned char* rgb,int height,int width,GstSample* sample,
                     double* affine,unsigned char* plane,int64_t* gray_ready,void (*on_ready)()) {
    return motion_run_profiled(state,rgb,height,width,sample,affine,plane,gray_ready,on_ready,nullptr);
}
int motion_run(Motion* state,const unsigned char* rgb,int height,int width,double* affine,unsigned char* plane,void (*on_ready)()) {
    int64_t stamp;
    return motion_run_timed(state,rgb,height,width,nullptr,affine,plane,&stamp,on_ready);
}
aerial::BotSort* track_open() {
    aerial::TrackerConfig cfg;
    cfg.low_thresh=.005f; cfg.high_thresh=.04999f; cfg.new_track_thresh=.05f;
    cfg.match_thresh=.98f; cfg.gmc_method="external";
    return new aerial::BotSort(cfg);
}
void track_close(aerial::BotSort* state) {delete state;}
int track_run(aerial::BotSort* state,const float* boxes,int n,double seconds,double* affine,int64_t* ids) {
    return checked([&]{
        std::vector<aerial::Detection> detections;
        for(int i=0;i<n;++i) {
            const float* b=boxes+5*i;
            detections.push_back({cv::Rect2f(b[0],b[1],b[2]-b[0],b[3]-b[1]),b[4],0});
        }
        const auto tracks=state->update(detections,cv::Mat(2,3,CV_64F,affine),seconds);
        for(const auto& t:tracks) {
            if(!t.detection_updated) continue;
            ensure(t.source_row>=0 && t.source_row<n && !ids[t.source_row],"invalid association index");
            ids[t.source_row]=t.track_id;
        }
    });
}
void opencv_threads(int n) {cv::setNumThreads(n);}
}
extern "C" int nms_decoded(const float* output,int height,int width,float* result,int* count) {
    return checked([&]{
        constexpr int grid=33600;
        auto shape=letterbox(width,height);
        std::vector<float> scores;
        std::vector<cv::Rect2d> proposals;
        for(int i=0;i<grid;++i) {
            if(output[4*grid+i]<=threshold) continue;
            double w=output[2*grid+i],h=output[3*grid+i];
            proposals.emplace_back(output[i]-.5*w,output[grid+i]-.5*h,w,h);
            scores.push_back(output[4*grid+i]);
        }
        std::vector<int> kept;
        cv::dnn::NMSBoxes(proposals,scores,threshold,.7f,kept);
        *count=0;
        for(size_t j=0;j<std::min(kept.size(),size_t(300));++j) {
            int k=kept[j];
            const auto& b=proposals[k];
            auto x=[&](double p){return std::clamp((p-shape.left)*width/shape.resized_w,0.,double(width));};
            auto y=[&](double p){return std::clamp((p-shape.top)*height/shape.resized_h,0.,double(height));};
            if(x(b.x+b.width)<=x(b.x) || y(b.y+b.height)<=y(b.y)) continue;
            result[0]=x(b.x); result[1]=y(b.y); result[2]=x(b.x+b.width);
            result[3]=y(b.y+b.height); result[4]=scores[k]; result+=5;
            ++*count;
        }
    });
}

// The packaged DFL decoder is pointwise across cells. NMS only consumes those
// whose sigmoid score passes the configured threshold.
extern "C" void decode_level(const int8_t* reg,const int8_t* cls,int grid,int stride,
                             const float* sigmoid,const float* exponent,float* decoded,int offset) {
    const int cells=grid*grid, total=33600;
    for(int i=0;i<cells;++i) {
        const float score=sigmoid[int(cls[i])+128];
        decoded[4*total+offset+i]=score;
        if(score<=threshold) continue;
        float d[4];
        for(int a=0;a<4;++a) {
            const auto* base=reg+16*a*cells+i;
            int high=-128;
            for(int k=0;k<16;++k) high=std::max(high,int(base[k*cells]));
            float sum=0,weighted=0;
            for(int k=0;k<16;++k) {
                const float weight=exponent[high-int(base[k*cells])];
                sum+=weight; weighted+=k*weight;
            }
            d[a]=weighted/sum;
        }
        const float cx=i%grid+.5f,cy=i/grid+.5f;
        const float left=cx-d[0],top=cy-d[1],right=cx+d[2],bottom=cy+d[3];
        decoded[offset+i]=(left+right)*(.5f*stride);
        decoded[total+offset+i]=(top+bottom)*(.5f*stride);
        decoded[2*total+offset+i]=(right-left)*stride;
        decoded[3*total+offset+i]=(bottom-top)*stride;
    }
}
