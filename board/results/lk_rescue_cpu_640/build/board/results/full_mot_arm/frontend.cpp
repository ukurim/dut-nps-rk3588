#define main archived_video_probe
#include "../r0_single_int8_20261121/video_r0.cpp"
#undef main

namespace {
thread_local std::string last_error;
struct Front {
    std::unique_ptr<Detector> detector;
    struct Slot {
        OriginalRgb original;
        cv::Mat rgb;
        bool mapped=false;
        void release() {
            if(mapped) {original.end_cpu_access(); mapped=false;}
        }
    };
    std::array<Slot,3> slots;
    Slot& slot(int index) {return slots.at(index);}
    SingleGeometry geometry;
    Pipeline pipe;
    GstSample* sample=nullptr;
    Shape shape{};
    bool bt709=false;
    explicit Front(const char* model) {
        if(model) detector=std::make_unique<Detector>(model,3,true);
    }
    void release() {
        if(sample) {gst_sample_unref(sample); sample=nullptr;}
    }
    ~Front() {release(); for(auto& s:slots) s.release();}
};
template<class F> int checked(F operation) {
    try {operation(); return 0;}
    catch(const std::exception& e) {last_error=e.what(); return -1;}
}
}
extern "C" {
const char* mot_error() {return last_error.c_str();}
int mot_open(Front** out,const char* model) {
    return checked([&]{gst_init(nullptr,nullptr); *out=new Front(model);});
}
int mot_start(Front* f,const char* video) {
    return checked([&]{f->pipe.open(video,true,true,true);});
}
int mot_start_window(Front* f,const char* video,int count,int latest) {
    return checked([&]{
        ensure(count>0 && count<std::numeric_limits<int>::max(),"invalid source window size");
        f->pipe.open(video,true,true,!latest,count);
    });
}
int mot_window_times(Front* f,int count,long long* output) {
    return checked([&]{
        auto& trace=f->pipe.trace;
        const std::lock_guard<std::mutex> lock(trace.lock);
        int n=0;
        for(const auto& entry:trace.times) {
            if(n==count) break;
            const auto& stamps=entry.second;
            ensure(stamps[0]!=Point{} && stamps[1]>=stamps[0] && stamps[2]>=stamps[1],"incomplete source timeline");
            *output++=entry.first;
            for(const auto& stamp:stamps)
                *output++=std::chrono::duration_cast<std::chrono::nanoseconds>(stamp.time_since_epoch()).count();
            ++n;
        }
        ensure(n==count,"incomplete decoded prefix");
    });
}
int mot_next_at(Front* f,int slot,int* dims,long long* times,unsigned char** data) {
    return checked([&]{
        f->release();
        auto& frame=f->slot(slot);
        frame.release();
        f->sample=gst_app_sink_try_pull_sample(f->pipe.sink,4*GST_SECOND);
        ensure(f->sample,"MPP stream ended before requested prefix");
        auto pulled=Clock::now();
        auto* buffer=gst_sample_get_buffer(f->sample);
        const auto pts=GST_BUFFER_PTS(buffer);
        auto stages=f->pipe.timings(pts);
        GstVideoInfo info{};
        ensure(gst_video_info_from_caps(&info,gst_sample_get_caps(f->sample)),"missing video caps");
        f->shape=letterbox(GST_VIDEO_INFO_WIDTH(&info),GST_VIDEO_INFO_HEIGHT(&info));
        f->bt709=info.colorimetry.matrix==GST_VIDEO_COLOR_MATRIX_BT709;
        frame.rgb=frame.original.convert(buffer,f->shape,f->bt709,{});
        frame.mapped=true;
        dims[0]=f->shape.height; dims[1]=f->shape.width;
        times[0]=pts;
        auto ns=[](Point p){return std::chrono::duration_cast<std::chrono::nanoseconds>(p.time_since_epoch()).count();};
        times[1]=ns(stages[0]);times[2]=ns(stages[1]);times[3]=ns(pulled);
        *data=frame.rgb.data;
    });
}
int mot_next(Front* f,int* dims,long long* times,unsigned char** data) {
    return mot_next_at(f,0,dims,times,data);
}
int mot_detect(Front* f,float* boxes,int* n) {
    return checked([&]{
        ensure(bool(f->detector),"no detector attached to capture");
        f->detector->prepare_dma(gst_sample_get_buffer(f->sample),f->shape,f->bt709);
        f->detector->infer();
        f->detector->sync_outputs(DMA_BUF_SYNC_START);
        std::vector<Detection> rows;
        f->detector->detect(f->shape,rows);
        f->detector->sync_outputs(DMA_BUF_SYNC_END);
        *n=rows.size();
        for(const auto& r:rows) {
            std::copy(r.box.begin(),r.box.end(),boxes);boxes[4]=r.score;boxes[5]=0;boxes+=6;
        }
    });
}
int mot_crops_at(Front* f,int slot,const float* boxes,int n,float* pixels,float* rois,float* geo) {
    return checked([&]{
        for(int i=0;i<n;++i) {
            Refiner::Box box;
            std::copy_n(boxes+4*i,4,box.begin());
            f->geometry.prepare(f->slot(slot).rgb,box,pixels+i*Refiner::patch_size,rois+i*4,geo+i*4);
        }
    });
}
int mot_crops(Front* f,const float* boxes,int n,float* pixels,float* rois,float* geo) {
    return mot_crops_at(f,0,boxes,n,pixels,rois,geo);
}
void mot_close(Front* f) {delete f;}
}
