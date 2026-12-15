#include "../full_mot_arm/frontend.cpp"
#include "../lk_latency_jrtgKGuG/lk.hpp"
#include "../p2_residual_opt_20261121/scheduled_lk_opt.hpp"
#include "../p2_residual_opt_20261121/residual_opt.hpp"
#include "aerial/bot_sort.hpp"
#include <future>
#include <cstdlib>
#include <sched.h>
#include "stripe_corners.hpp"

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
    const bool full_lk = std::getenv("MOT87_FULL_LK") != nullptr;
    cv::Mat previous;
    bool concurrent_residual=false;
    bool fallback_enabled=std::getenv("LK87_PAIR_FALLBACK")!=nullptr;
    cv::Mat previous_gray;
    const bool striped=std::getenv("LK87_STRIPE_RESCUE")!=nullptr;
    const bool big_rescue=std::getenv("LK_RESCUE_BIG")!=nullptr;
    const bool independent_lanes=std::getenv("LK_RESCUE_OWN_LANES")!=nullptr;
    StripeCorners stripe_corners{32};
    const bool overlap_pyramid=std::getenv("LK_OVERLAP_FULL_PYRAMID")!=nullptr;
    cv::Mat cached_gray;
    std::vector<cv::Mat> cached_pyramid;
    std::ofstream fallback_log;
    std::ofstream points_log;
    int ordinal=0;
    Motion() {
        if(const char* path=std::getenv("LK87_POINT_AUDIT")) {
            points_log.exceptions(std::ios::failbit|std::ios::badbit);
            points_log.open(path);
            points_log<<"ordinal,index,x0,y0,x1,y1,status,inlier\n";
            points_log<<std::setprecision(9);
        }
        if(const char* path=std::getenv("LK87_FALLBACK_AUDIT")) {
            fallback_log.exceptions(std::ios::failbit|std::ios::badbit);
            fallback_log.open(path);
            fallback_log<<"ordinal,half_valid,half_inliers,full_valid,full_inliers,used,extra_ms,corner_ms,pyramids_ms,flow_ms,fit_ms,reused_previous_pyramid,rescue_start_ns,rescue_end_ns,cpu_before,cpu_inside,cpu_after\n";
        }
    }
};

struct RescueTimes { double corner=0, pyramids=0, flow=0, fit=0; bool reused_previous=false; };

class RescueAffinity {
    cpu_set_t previous_{};
    bool changed_=false;
public:
    explicit RescueAffinity(bool enabled) {
        if(!enabled) return;
        ensure(sched_getaffinity(0,sizeof(previous_),&previous_)==0,"read rescue affinity");
        cpu_set_t big;
        CPU_ZERO(&big);
        for(int cpu=4;cpu<8;++cpu) if(CPU_ISSET(cpu,&previous_)) CPU_SET(cpu,&big);
        ensure(CPU_COUNT(&big)>0 && sched_setaffinity(0,sizeof(big),&big)==0,"pin rescue to A76");
        changed_=true;
    }
    void restore() {
        if(!changed_) return;
        ensure(sched_setaffinity(0,sizeof(previous_),&previous_)==0,"restore rescue affinity");
        changed_=false;
    }
    ~RescueAffinity() { if(changed_) sched_setaffinity(0,sizeof(previous_),&previous_); }
};

void build_full_pyramid(const cv::Mat& gray,std::vector<cv::Mat>& pyramid) {
    cv::buildOpticalFlowPyramid(gray,pyramid,{21,21},3,true,cv::BORDER_REFLECT_101,cv::BORDER_CONSTANT,false);
}

double time_ms(Point start,Point end) {
    return std::chrono::duration<double,std::milli>(end-start).count();
}

bool recover_affine(Motion& state,const cv::Mat& previous,const cv::Mat& current,LkResult& result,
                    int& full_valid,int& full_inliers,RescueTimes& times) {
    std::vector<cv::Point2f> points,forward,source,destination;
    std::vector<cv::Mat> pyramid_a,pyramid_b;
    std::future<void> current_job;
    const auto start=Clock::now();
    if(state.overlap_pyramid)
        current_job=std::async(std::launch::async,[&]{build_full_pyramid(current,pyramid_b);});
    if(state.striped) state.stripe_corners.detect(previous,points,state.independent_lanes);
    else cv::goodFeaturesToTrack(previous,points,1000,.01,0,cv::noArray(),3);
    const auto selected=Clock::now();
    times.corner=time_ms(start,selected);
    if(points.size()<8) {
        if(current_job.valid()) current_job.get();
        return false;
    }
    // previous_gray is the actual preceding processed image, including after a source-frame skip.
    // Keep an owning reference in cached_gray so its storage cannot be recycled under the key.
    if(state.overlap_pyramid && previous.data==state.cached_gray.data) {
        pyramid_a.swap(state.cached_pyramid);
        times.reused_previous=true;
    } else {
        build_full_pyramid(previous,pyramid_a);
    }
    if(current_job.valid()) {
        current_job.get();
        state.cached_gray=current;
        state.cached_pyramid=pyramid_b;
    } else {
        build_full_pyramid(current,pyramid_b);
    }
    std::vector<unsigned char> status;
    std::vector<float> errors;
    const auto pyramid_done=Clock::now();
    times.pyramids=time_ms(selected,pyramid_done);
    cv::calcOpticalFlowPyrLK(pyramid_a,pyramid_b,points,forward,status,errors);
    const auto flow_done=Clock::now();
    times.flow=time_ms(pyramid_done,flow_done);
    for(size_t i=0;i<status.size();++i) {
        if(status[i]) {
            source.push_back(points[i]);
            destination.push_back(forward[i]);
        }
    }
    full_valid=static_cast<int>(source.size());
    if(full_valid<8) return false;
    cv::Mat mask;
    auto affine=cv::estimateAffinePartial2D(source,destination,mask,cv::RANSAC);
    times.fit=time_ms(flow_done,Clock::now());
    if(state.points_log.is_open()) {
        int j=0;
        for(size_t i=0;i<points.size();++i) {
            const int inlier=status[i] && !mask.empty() ? int(mask.at<unsigned char>(j)) : -1;
            j+=status[i]!=0;
            state.points_log<<state.ordinal<<','<<i<<','<<points[i].x<<','<<points[i].y<<','
                            <<forward[i].x<<','<<forward[i].y<<','<<int(status[i])<<','<<inlier<<'\n';
        }
    }
    if(affine.empty()) return false;
    full_inliers=cv::countNonZero(mask);
    if(full_inliers<8 || 2*full_inliers<full_valid) return false;
    for(int y=0;y<2;++y) for(int x=0;x<3;++x)
        result.affine[y*3+x]=affine.at<double>(y,x);
    result.estimated=true;
    return true;
}
}
extern "C" {
Motion* motion_open() { return new Motion; }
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
        cv::Mat half, gray;
        ensure(!state->full_lk || !sample,"full-resolution LK comparison requires the RGB input");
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
            cv::cvtColor(cv::Mat(height,width,CV_8UC3,const_cast<unsigned char*>(rgb)),gray,cv::COLOR_RGB2GRAY);
            cv::resize(gray,half,{width/2,height/2});
        }
        *gray_ready=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
        LkResult result;
        LkMilestones lk_marks;
        std::future<void> residual_job;
        ++state->ordinal;
        state->tracker.step(state->full_lk ? gray : half, state->full_lk ? 1. : 2.,result,true,[&](const LkResult& baseline) {
            LkResult fit=baseline;
            if(state->fallback_enabled && !state->previous_gray.empty() &&
               (baseline.inliers<8 || 2*baseline.inliers<baseline.tracked)) {
                const auto started=Clock::now();
                int valid=0,inliers=0;
                RescueTimes times;
                const int cpu_before=sched_getcpu();
                RescueAffinity affinity(state->big_rescue);
                const int cpu_inside=sched_getcpu();
                const bool used=recover_affine(*state,state->previous_gray,gray,fit,valid,inliers,times);
                affinity.restore();
                const auto finished=Clock::now();
                if(state->fallback_log.is_open()) {
                    const double ms=std::chrono::duration<double,std::milli>(finished-started).count();
                    state->fallback_log<<state->ordinal<<','<<baseline.tracked<<','<<baseline.inliers<<','
                                       <<valid<<','<<inliers<<','<<used<<','<<ms<<','<<times.corner<<','
                                       <<times.pyramids<<','<<times.flow<<','<<times.fit<<','<<times.reused_previous<<','
                                       <<clock_ns(started)<<','<<clock_ns(finished)<<','<<cpu_before<<','
                                       <<cpu_inside<<','<<sched_getcpu()<<'\n';
                }
            } else if(!state->cached_pyramid.empty()) {
                state->cached_pyramid.clear();
                state->cached_gray.release();
            }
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
        if(state->fallback_enabled) state->previous_gray=gray;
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
