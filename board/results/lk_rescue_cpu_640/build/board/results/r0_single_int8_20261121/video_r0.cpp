#include "../g0r0_single_ab_N2Y7iJnn/single.hpp"
#include "single_rknn.hpp"
#include <stddef.h>
#include "rknn_api.h"
#include "dma_alloc.h"
#include "r0_geometry.hpp"

#include <algorithm>
#include <array>
#include <arm_neon.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <linux/dma-buf.h>
#include <map>
#include <memory>
#include <mutex>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rga/im2d.h>
#include <rga/rga.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <vector>

#include <gst/allocators/gstdmabuf.h>
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

namespace {
using Clock = std::chrono::steady_clock;
using Point = Clock::time_point;
#ifndef Z1_INPUT_SIDE
#define Z1_INPUT_SIDE 960
#endif
constexpr int side = Z1_INPUT_SIDE;
constexpr int input_bytes = side * side * 3;
constexpr float threshold = .005f;
constexpr int heads = 6;

double ms(Point a, Point b) { return std::chrono::duration<double,std::milli>(b-a).count(); }
void ensure(bool ok, const char* operation) { if (!ok) throw std::runtime_error(operation); }
void check(int code, const char* operation) {
    if (code) throw std::runtime_error(std::string(operation) + " returned " + std::to_string(code));
}

struct Shape {
    int width, height, resized_w, resized_h, left, top;
};
Shape letterbox(int width, int height) {
    const double scale = double(side) / std::max(width, height);
    const int rw = std::min(side, int(std::ceil(width * scale)));
    const int rh = std::min(side, int(std::ceil(height * scale)));
    return {width, height, rw, rh, (side-rw)/2, (side-rh)/2};
}
struct Context {
    rknn_context id{};
    std::array<rknn_tensor_mem*,heads+1> dma{};
    ~Context() {
        for (auto* mem : dma) if (mem) rknn_destroy_mem(id,mem);
        if (id) rknn_destroy(id);
    }
};
struct RgaHandle {
    rga_buffer_handle_t handle{};
    ~RgaHandle() { if (handle) releasebuffer_handle(handle); }
};

void xor_sign(std::uint8_t* begin, size_t len) {
    const auto mask = vdupq_n_u8(128);
    size_t i = 0;
    for (; i + 16 <= len; i+=16) vst1q_u8(begin+i,veorq_u8(vld1q_u8(begin+i),mask));
    for (; i<len; ++i) begin[i] ^= 128;
}
void dma_sync(int fd, std::uint64_t flags) {
    dma_buf_sync sync{flags};
    ensure(ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0, "DMA_BUF_IOCTL_SYNC");
}

struct Head {
    rknn_tensor_attr logical{};
    std::vector<std::int8_t> compact;
    const std::int8_t* bytes = nullptr;
    int grid = 0, channels = 0, block = 0;
    std::array<float,256> lookup{};

    std::int8_t at(int cell, int channel) const {
        const int plane = grid*grid;
        const int index = block ? ((channel/block)*plane + cell)*block + channel%block
                                : channel*plane + cell;
        return bytes[index];
    }
};
struct Detection {Refiner::Box box; float score;};
struct Detections {
    size_t count;
    unsigned checksum;
};

struct ExternalInput {
    int fd = -1;
    void* address = nullptr;
    ~ExternalInput() { if (fd >= 0) dma_buf_free(input_bytes, &fd, address); }
};

class Detector {
public:
    Detector(const char* model, int mask, bool bound) : bound_(bound) {
        check(rknn_init(&ctx_.id, const_cast<char*>(model), 0, 0, nullptr), "rknn_init");
        check(rknn_set_core_mask(ctx_.id, static_cast<rknn_core_mask>(mask)), "rknn_set_core_mask");
        rknn_sdk_version sdk{};
        check(rknn_query(ctx_.id,RKNN_QUERY_SDK_VERSION,&sdk,sizeof(sdk)),"query version");
        std::cerr << "runtime " << sdk.api_version << " driver " << sdk.drv_version << " mask=" << mask << '\n';
        rknn_input_output_num count{};
        check(rknn_query(ctx_.id,RKNN_QUERY_IN_OUT_NUM,&count,sizeof(count)),"query tensor count");
        ensure(count.n_input == 1 && count.n_output == heads, "expected 1 input and 6 outputs");
        rknn_tensor_attr input{};
        check(rknn_query(ctx_.id,RKNN_QUERY_NATIVE_INPUT_ATTR,&input,sizeof(input)),"query native input");
        ensure(input.size_with_stride==input_bytes && input.type==RKNN_TENSOR_INT8 &&
               input.fmt==RKNN_TENSOR_NHWC && input.zp==-128 &&
               std::abs(input.scale-1.f/255)<1e-8f, "unexpected INT8 input");
        if (bound_) {
            bind(0,input);
            dst_.handle=importbuffer_fd(ctx_.dma[0]->fd,input_bytes);
            ensure(dst_.handle != 0, "RGA could not import the RKNN input DMA-BUF");
            input_ = static_cast<std::uint8_t*>(ctx_.dma[0]->virt_addr);
        } else {
            input_copy_.resize(input_bytes);
            input_=input_copy_.data();
        }
        for (int i=0;i<heads;++i) {
            auto& view=outputs_[i];
            view.logical.index=i;
            check(rknn_query(ctx_.id,RKNN_QUERY_OUTPUT_ATTR,&view.logical,sizeof(view.logical)),"query logical output");
            view.grid=(side/4)>>(i/2);
            view.channels=i%2?1:64;
            ensure(view.logical.type==RKNN_TENSOR_INT8 && view.logical.fmt==RKNN_TENSOR_NCHW &&
                   view.logical.n_dims==4 && view.logical.dims[0]==1 &&
                   view.logical.dims[1]==unsigned(view.channels) &&
                   view.logical.dims[2]==unsigned(view.grid) && view.logical.dims[3]==unsigned(view.grid),
                   "unexpected logical output");
            if (bound_) {
                rknn_tensor_attr native{};
                native.index=i;
                check(rknn_query(ctx_.id,RKNN_QUERY_NATIVE_OUTPUT_ATTR,&native,sizeof(native)),"query native output");
                ensure(native.type==RKNN_TENSOR_INT8 && native.fmt==RKNN_TENSOR_NC1HWC2 &&
                       native.n_dims==5 && native.dims[0]==1 && native.dims[2]==unsigned(view.grid) &&
                       native.dims[3]==unsigned(view.grid) && native.size==native.size_with_stride &&
                       native.size==native.dims[1]*native.dims[2]*native.dims[3]*native.dims[4] &&
                       native.zp==view.logical.zp && native.scale==view.logical.scale,
                       "unsupported native output layout");
                bind(i+1,native);
                view.block=native.dims[4];
                view.bytes=static_cast<const std::int8_t*>(ctx_.dma[i+1]->virt_addr);
            } else {
                view.compact.resize(view.logical.size);
                view.bytes=view.compact.data();
            }
            for (int b=0;b<256;++b) {
                float scale=view.logical.scale;
                view.lookup[b]=i%2 ? 1.f/(1.f+std::exp(-((b-128)-view.logical.zp)*scale))
                                   : std::exp(-b*scale);
            }
        }
    }

    void prepare_bgr(GstBuffer* buffer, GstVideoInfo& info, const Shape& s, bool cache_bgr) {
        GstVideoFrame mapped{};
        ensure(gst_video_frame_map(&mapped,&info,buffer,GST_MAP_READ),"map BGR");
        try {
            cv::Mat bgr(s.height,s.width,CV_8UC3,GST_VIDEO_FRAME_PLANE_DATA(&mapped,0),
                        GST_VIDEO_FRAME_PLANE_STRIDE(&mapped,0));
            if (cache_bgr) {
                bgr.copyTo(cached_bgr_);
                bgr=cached_bgr_;
            }
            rgb_.create(side,side,CV_8UC3);
            rgb_.setTo(cv::Scalar(114,114,114));
            cv::resize(bgr,resized_,{s.resized_w,s.resized_h},0,0,cv::INTER_LINEAR);
            cv::Mat roi=rgb_(cv::Rect(s.left,s.top,s.resized_w,s.resized_h));
            cv::cvtColor(resized_,roi,cv::COLOR_BGR2RGB);
            cv::Mat input(side,side,CV_8SC3,input_);
            rgb_.convertTo(input,CV_8S,1,-128);
        } catch (...) {
            gst_video_frame_unmap(&mapped);
            throw;
        }
        gst_video_frame_unmap(&mapped);
    }

    void prepare_dma(GstBuffer* buffer, const Shape& s, bool bt709) {
        ensure(gst_buffer_n_memory(buffer)==1,"expected one NV12 DMA-BUF");
        auto* memory=gst_buffer_peek_memory(buffer,0);
        auto* meta=gst_buffer_get_video_meta(buffer);
        ensure(meta && meta->n_planes==2 && gst_is_dmabuf_memory(memory) && memory->offset==0 &&
               meta->offset[0]==0 && meta->stride[0]>0 && meta->stride[0]==meta->stride[1] &&
               meta->offset[1]%meta->stride[0]==0,"expected contiguous NV12 DMA-BUF");
        const int w_stride=meta->stride[0], h_stride=meta->offset[1]/w_stride;
        RgaHandle src_handle{importbuffer_fd(gst_dmabuf_memory_get_fd(memory),memory->size)};
        ensure(src_handle.handle!=0,"RGA could not import MPP DMA-BUF");
        auto src=wrapbuffer_handle(src_handle.handle,s.width,s.height,RK_FORMAT_YCbCr_420_SP,w_stride,h_stride);
        auto dst=wrapbuffer_handle(dst_.handle,side,side,RK_FORMAT_RGB_888);
        src.color_space_mode=bt709?IM_YUV_TO_RGB_BT709_LIMIT:IM_YUV_TO_RGB_BT601_LIMIT;
        const auto status=improcess(src,dst,{}, {0,0,s.width,s.height},
                                   {s.left,s.top,s.resized_w,s.resized_h},{},-1,nullptr,nullptr,IM_SYNC);
        if (status!=IM_STATUS_SUCCESS && status!=IM_STATUS_NOERROR) {
            throw std::runtime_error(std::string("RGA NV12 to RGB letterbox: ")+imStrError(status));
        }
        // RKNN is bound to signed RGB. Convert on the shared DMA buffer in place.
        dma_sync(ctx_.dma[0]->fd,DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
        for (int y=0;y<side;++y) {
            auto* row=input_+y*side*3;
            if (y<s.top || y>=s.top+s.resized_h) std::memset(row,242,side*3);
            else {
                std::memset(row,242,s.left*3);
                xor_sign(row+s.left*3,s.resized_w*3);
                std::memset(row+(s.left+s.resized_w)*3,242,(side-s.left-s.resized_w)*3);
            }
        }
        dma_sync(ctx_.dma[0]->fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    }

    void copy_input_from(const Detector& other) { std::memcpy(input_,other.input_,input_bytes); }

    void dump_rgb(const std::string& path) const {
        cv::Mat rgb(side,side,CV_8UC3);
        std::memcpy(rgb.data,input_,input_bytes);
        xor_sign(rgb.data,input_bytes);
        cv::Mat bgr;
        cv::cvtColor(rgb,bgr,cv::COLOR_RGB2BGR);
        ensure(cv::imwrite(path,bgr),"write prepared frame preview");
    }

    std::array<double,3> infer() {
        const auto start=Clock::now();
        if (!bound_) {
            rknn_input input{};
            input.type=RKNN_TENSOR_INT8;
            input.fmt=RKNN_TENSOR_NHWC;
            input.pass_through=1;
            input.buf=input_;
            input.size=input_bytes;
            check(rknn_inputs_set(ctx_.id,1,&input),"rknn_inputs_set");
        }
        const auto submitted=Clock::now();
        check(rknn_run(ctx_.id,nullptr),"rknn_run");
        const auto ran=Clock::now();
        if (!bound_) {
            std::array<rknn_output,heads> result{};
            for (int i=0;i<heads;++i) {
                result[i].index=i;
                result[i].is_prealloc=1;
                result[i].buf=outputs_[i].compact.data();
                result[i].size=outputs_[i].compact.size();
            }
            check(rknn_outputs_get(ctx_.id,heads,result.data(),nullptr),"rknn_outputs_get");
            check(rknn_outputs_release(ctx_.id,heads,result.data()),"rknn_outputs_release");
        }
        return {ms(start,submitted),ms(submitted,ran),ms(ran,Clock::now())};
    }

    void compare_heads(const Detector& other) const {
        for(int i=0;i<heads;++i) {
            int mismatch=0;
            for(int c=0;c<outputs_[i].channels;++c) {
                for(int cell=0;cell<outputs_[i].grid*outputs_[i].grid;++cell) {
                    mismatch+=outputs_[i].at(cell,c)!=other.outputs_[i].at(cell,c);
                }
            }
            if(mismatch) throw std::runtime_error("raw tensor mismatch at head "+std::to_string(i)
                                                   +": "+std::to_string(mismatch));
        }
    }

    void sync_outputs(std::uint64_t phase) const {
        if (!bound_) return;
        for (int i=1;i<=heads;++i) dma_sync(ctx_.dma[i]->fd,phase | DMA_BUF_SYNC_READ);
    }

    Detections detect(const Shape& s,std::vector<Detection>& raw) const {
        std::vector<cv::Rect2d> boxes;
        std::vector<float> scores;
        for (int level=0;level<3;++level) {
            const auto& box=outputs_[2*level];
            const auto& cls=outputs_[2*level+1];
            const float stride=4<<level;
            for (int cell=0;cell<box.grid*box.grid;++cell) {
                const float score=cls.lookup[cls.at(cell,0)+128];
                if (score<=threshold) continue;
                float d[4]{};
                for (int a=0;a<4;++a) {
                    std::array<int,16> values{};
                    for (int b=0;b<16;++b) values[b]=box.at(cell,a*16+b);
                    int maximum=*std::max_element(values.begin(),values.end());
                    float sum=0, weighted=0;
                    for (int b=0;b<16;++b) {
                        const float weight=box.lookup[maximum-values[b]];
                        sum+=weight;
                        weighted+=weight*b;
                    }
                    d[a]=weighted/sum*stride;
                }
                const float x=(cell%box.grid+.5f)*stride, y=(cell/box.grid+.5f)*stride;
                boxes.emplace_back(x-d[0],y-d[1],d[0]+d[2],d[1]+d[3]);
                scores.push_back(score);
            }
        }
        std::vector<int> kept;
        cv::dnn::NMSBoxes(boxes,scores,threshold,.7f,kept);
        Detections result{};
        const double sx=double(s.resized_w)/s.width, sy=double(s.resized_h)/s.height;
        for (size_t i=0;i<std::min(kept.size(),size_t(300));++i) {
            const auto& box=boxes[kept[i]];
            const double x1=std::clamp((box.x-s.left)/sx,0.0,double(s.width));
            const double y1=std::clamp((box.y-s.top)/sy,0.0,double(s.height));
            const double x2=std::clamp((box.x+box.width-s.left)/sx,0.0,double(s.width));
            const double y2=std::clamp((box.y+box.height-s.top)/sy,0.0,double(s.height));
            if (x2>x1 && y2>y1) {
                raw.push_back({{float(x1),float(y1),float(x2),float(y2)},scores[kept[i]]});
                ++result.count;
                result.checksum+=std::lround(x1+x2+y1+y2+scores[kept[i]]*1e4);
            }
        }
        return result;
    }

private:
    void bind(int slot, rknn_tensor_attr attr) {
        if (slot == 0) {
            ensure(attr.size_with_stride == input_bytes, "unexpected external input size");
            check(dma_buf_alloc(DMA_HEAP_DMA32_PATH, input_bytes, &external_.fd, &external_.address),
                  "allocate DMA32 input");
            ctx_.dma[slot]=rknn_create_mem_from_fd(ctx_.id,external_.fd,external_.address,input_bytes,0);
        } else {
            ctx_.dma[slot]=rknn_create_mem(ctx_.id,attr.size_with_stride);
        }
        ensure(ctx_.dma[slot] && ctx_.dma[slot]->virt_addr,"rknn_create_mem");
        attr.pass_through=1;
        check(rknn_set_io_mem(ctx_.id,ctx_.dma[slot],&attr),"rknn_set_io_mem");
    }
    ExternalInput external_;
    Context ctx_;
    RgaHandle dst_;
    const bool bound_;
    std::array<Head,heads> outputs_;
    std::vector<std::uint8_t> input_copy_;
    std::uint8_t* input_=nullptr;
    cv::Mat rgb_,resized_,cached_bgr_;
};

struct Trace {
    std::mutex lock;
    size_t capacity=512;
    std::map<GstClockTime,std::array<Point,3>> times;
};
struct Probe { Trace* trace; unsigned stage; };
GstPadProbeReturn timestamp(GstPad*,GstPadProbeInfo* info,gpointer pointer) {
    auto* buffer=GST_PAD_PROBE_INFO_BUFFER(info);
    if (buffer && GST_BUFFER_PTS_IS_VALID(buffer)) {
        auto& probe=*static_cast<Probe*>(pointer);
        const std::lock_guard<std::mutex> lock(probe.trace->lock);
        auto& times=probe.trace->times[GST_BUFFER_PTS(buffer)];
        times[probe.stage]=Clock::now();
        if (probe.trace->times.size()>probe.trace->capacity) probe.trace->times.erase(probe.trace->times.begin());
    }
    return GST_PAD_PROBE_OK;
}

struct Pipeline {
    GstElement* pipe=nullptr;
    GstAppSink* sink=nullptr;
    Trace trace;
    std::array<Probe,3> probes{{{&trace,0},{&trace,1},{&trace,2}}};
    ~Pipeline() {
        if(pipe) gst_element_set_state(pipe,GST_STATE_NULL);
        if(sink) gst_object_unref(sink);
        if(pipe) gst_object_unref(pipe);
    }
    void open(const std::string& file,bool dma,bool realtime,bool keep_all=false,int prefix=0) {
        trace.capacity=std::max<size_t>(512,static_cast<size_t>(prefix)+32);
        ensure(file.find_first_of("\"\\\n") == std::string::npos, "unsupported video path");
        const std::string format=dma ? "NV12" : "BGR";
        const std::string command="filesrc location=\""+file+"\" ! qtdemux ! h264parse ! identity sync="+
            (realtime?"true":"false")+" ! mppvideodec name=decoder arm-afbc=false format="+format+
            " ! video/x-raw"+(dma?std::string("(memory:DMABuf)"):"")+",format="+format+
            (prefix>0 ? " ! identity eos-after="+std::to_string(prefix+1) : "")+
            " ! appsink name=frames sync=false max-buffers=1 drop="+(realtime && !keep_all?"true":"false");
        GError* error=nullptr;
        pipe=gst_parse_launch(command.c_str(),&error);
        if (error) {
            std::string message=error->message;
            g_error_free(error);
            throw std::runtime_error(message);
        }
        ensure(pipe,"parse MPP pipeline");
        sink=GST_APP_SINK(gst_bin_get_by_name(GST_BIN(pipe),"frames"));
        auto* decoder=gst_bin_get_by_name(GST_BIN(pipe),"decoder");
        ensure(sink && decoder,"expected decoder and appsink");
        for (unsigned stage=0;stage<probes.size();++stage) {
            auto* element = stage == 2 ? GST_ELEMENT(sink) : decoder;
            auto* pad=gst_element_get_static_pad(element,stage==1?"src":"sink");
            ensure(pad,"expected decoder pad");
            gst_pad_add_probe(pad,GST_PAD_PROBE_TYPE_BUFFER,timestamp,&probes[stage],nullptr);
            gst_object_unref(pad);
        }
        gst_object_unref(decoder);
        ensure(gst_element_set_state(pipe,GST_STATE_PLAYING)!=GST_STATE_CHANGE_FAILURE,"start MPP pipeline");
    }

    std::array<Point,3> timings(GstClockTime pts) {
        const std::lock_guard<std::mutex> lock(trace.lock);
        const auto it=trace.times.find(pts);
        ensure(it!=trace.times.end() && it->second[0]!=Point{} && it->second[1]!=Point{} &&
               it->second[1]>=it->second[0] && it->second[2]>=it->second[1],"missing pipeline timestamp");
        return it->second;
    }
};

class OriginalRgb {
public:
    OriginalRgb() = default;
    OriginalRgb(const OriginalRgb&) = delete;
    OriginalRgb& operator=(const OriginalRgb&) = delete;
    ~OriginalRgb() {
        if (output_.handle) {
            releasebuffer_handle(output_.handle);
            output_.handle=0;
        }
        if (fd_>=0) dma_buf_free(bytes_,&fd_,image_.data);
    }
    const cv::Mat& convert(GstBuffer* buffer,const Shape& shape,bool bt709,im_rect region) {
        if (fd_<0) {
            void* address=nullptr;
            bytes_=size_t(shape.width)*shape.height*3;
            check(dma_buf_alloc(DMA_HEAP_DMA32_PATH,bytes_,&fd_,&address),"allocate original RGB");
            image_=cv::Mat(shape.height,shape.width,CV_8UC3,address);
            output_.handle=importbuffer_fd(fd_,bytes_);
            ensure(output_.handle,"import original RGB destination");
        }
        ensure(image_.cols==shape.width && image_.rows==shape.height,"video resolution changed");
        auto* memory=gst_buffer_peek_memory(buffer,0);
        auto* meta=gst_buffer_get_video_meta(buffer);
        ensure(gst_buffer_n_memory(buffer)==1 && gst_is_dmabuf_memory(memory) &&
               meta && meta->n_planes==2 && meta->offset[0]==0 && meta->stride[0]>0 &&
               meta->stride[0]==meta->stride[1] && meta->offset[1]%meta->stride[0]==0,"unexpected R0 NV12 layout");
        RgaHandle source{importbuffer_fd(gst_dmabuf_memory_get_fd(memory),memory->size)};
        ensure(source.handle,"import R0 NV12");
        auto from=wrapbuffer_handle(source.handle,shape.width,shape.height,RK_FORMAT_YCbCr_420_SP,
                                    meta->stride[0],meta->offset[1]/meta->stride[0]);
        from.color_space_mode=bt709?IM_YUV_TO_RGB_BT709_LIMIT:IM_YUV_TO_RGB_BT601_LIMIT;
        auto to=wrapbuffer_handle(output_.handle,shape.width,shape.height,RK_FORMAT_RGB_888);
        const auto status=improcess(from,to,{},region,region,{},-1,nullptr,nullptr,IM_SYNC);
        if(status!=IM_STATUS_SUCCESS && status!=IM_STATUS_NOERROR)
            throw std::runtime_error(std::string("full-resolution R0 RGB: ")+imStrError(status));
        dma_sync(fd_,DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        return image_;
    }
    void end_cpu_access() const {dma_sync(fd_,DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);}
private:
    int fd_=-1;
    size_t bytes_=0;
    RgaHandle output_;
    cv::Mat image_;
};

im_rect envelope(const std::vector<Detection>& rows,int count,const Shape& shape) {
    int x0=shape.width,y0=shape.height,x1=0,y1=0;
    for(int i=0;i<count;++i) {
        const auto& box=rows[i].box;
        const float r=SingleGeometry::field(box)*.5f;
        const float cx=(box[0]+box[2])*.5f,cy=(box[1]+box[3])*.5f;
        x0=std::min(x0,int(std::floor(cx-r))-2);
        y0=std::min(y0,int(std::floor(cy-r))-2);
        x1=std::max(x1,int(std::ceil(cx+r))+3);
        y1=std::max(y1,int(std::ceil(cy+r))+3);
    }
    // The halo covers bilinear neighbors. Align the integer envelope for NV12.
    x0=std::max(0,x0)&~15; y0=std::max(0,y0)&~15;
    x1=std::min(shape.width,(x1+15)&~15); y1=std::min(shape.height,(y1+15)&~15);
    if ((x1-x0)<64 || (y1-y0)<64 || (x1&1) || (y1&1)) return {};
    return {x0,y0,x1-x0,y1-y0};
}

}  // namespace



int main(int argc, char** argv) {
    try {
        ensure(argc==9,"usage: video_single G0 R0 VIDEO CPU_THREADS MAX_REFINED PTS_END_SEC CSV {roi|capture}");
        const int r0_mask=std::stoi(argv[4]);
        const int limit=std::stoi(argv[5]);
        const int seconds=std::stoi(argv[6]);
        const std::string crop_type=argv[8];
        const bool capture=crop_type=="capture";
        ensure(capture||crop_type=="roi","invalid mode");
        ensure(limit>=0 && limit<=64 && seconds>=3,"invalid frame window or cap");

        gst_init(nullptr,nullptr);
        cv::setNumThreads(2);
        Detector detector(argv[1],7,true);
        std::unique_ptr<SingleOrt> r0;
        std::unique_ptr<SingleRknn> r0_npu;
        if(limit && !capture) {
            const std::string model=argv[2];
            if(model.size()>=5 && model.substr(model.size()-5)==".onnx")
                r0=std::make_unique<SingleOrt>(argv[2],r0_mask);
            else r0_npu=std::make_unique<SingleRknn>(argv[2],r0_mask);
        }
        std::ofstream crops;
        GstClockTime next_capture=GST_SECOND;
        if(capture) {
            crops.open(argv[2],std::ios::binary);
            ensure(bool(crops),"open crop capture");
        }
        OriginalRgb original;
        SingleGeometry geometry;
        std::vector<float> pixels(size_t(limit)*Refiner::patch_size), rois(limit*4), geo(limit*4);
        std::vector<Refiner::Box> offsets(limit);
        Pipeline pipeline;
        pipeline.open(argv[3],true,!capture);
        std::ofstream report(argv[7]);
        ensure(bool(report),"open report");
        report << "pts_ns,decode_ms,age_ms,g0_prepare_ms,g0_npu_ms,g0_post_ms,g0_boxes_ms,"
                  "all_boxes,eligible,refined,rgb_ms,r0_crop_ms,r0_inputs_ms,r0_run_ms,"
                  "r0_outputs_ms,r0_decode_ms,r0_total_ms,total_ms,result_ms,checksum,rga_pixels\n";
        report << std::fixed << std::setprecision(6);
        const auto origin=Clock::now();
        std::vector<Detection> raw;
        raw.reserve(300);
        while (true) {
            std::unique_ptr<GstSample,decltype(&gst_sample_unref)> sample(
                gst_app_sink_try_pull_sample(pipeline.sink,3*GST_SECOND),gst_sample_unref);
            ensure(bool(sample),"MPP appsink timed out");
            const auto pulled=Clock::now();
            auto* buffer=gst_sample_get_buffer(sample.get());
            const auto pts=GST_BUFFER_PTS(buffer);
            ensure(GST_CLOCK_TIME_IS_VALID(pts),"invalid PTS from MPP");
            if(pts>=GstClockTime(seconds)*GST_SECOND) break;
            if(capture) {
                if(pts<next_capture) continue;
                next_capture+=GST_SECOND/5;
            }
            const auto source=pipeline.timings(pts);
            GstVideoInfo info{};
            ensure(gst_video_info_from_caps(&info,gst_sample_get_caps(sample.get())),"parse video caps");
            const auto shape=letterbox(GST_VIDEO_INFO_WIDTH(&info),GST_VIDEO_INFO_HEIGHT(&info));
            const bool bt709=info.colorimetry.matrix==GST_VIDEO_COLOR_MATRIX_BT709;
            detector.prepare_dma(buffer,shape,bt709);
            const auto ready=Clock::now();
            const auto stages=detector.infer();
            const auto npu_done=Clock::now();
            detector.sync_outputs(DMA_BUF_SYNC_START);
            raw.clear();
            const auto count=detector.detect(shape,raw).count;
            detector.sync_outputs(DMA_BUF_SYNC_END);
            const auto g0_done=Clock::now();
            // NMS returns confidence-ranked rows. Match the original pre-tracking threshold and top 64.
            const int eligible=std::min(64,int(std::count_if(raw.begin(),raw.end(),[](const auto& d){return d.score>=.05f;})));
            const int chosen=std::min(limit,eligible);
            double rgb_ms=0, crop_ms=0, decode_ms=0;
            Refiner::Timing timings;
            size_t rga_pixels=0;
            if(chosen) {
                const auto region=crop_type=="full"?im_rect{}:envelope(raw,chosen,shape);
                rga_pixels=region.width?size_t(region.width)*region.height:size_t(shape.width)*shape.height;
                const auto& image=original.convert(buffer,shape,bt709,region);
                const auto converted=Clock::now();
                rgb_ms=ms(g0_done,converted);
                for(int i=0;i<chosen;++i) {
                    const auto& d=raw[i];
                    ensure(d.score>=.05f,"NMS rows were not confidence-ranked");
                    geometry.prepare(image,d.box,pixels.data()+i*Refiner::patch_size,rois.data()+4*i,geo.data()+4*i);
                }
                original.end_cpu_access();
                crop_ms=ms(converted,Clock::now());
                if(capture) {
                    const auto write=[&](const float* values,size_t n) {
                        crops.write(reinterpret_cast<const char*>(values),n*sizeof(float));
                    };
                    for(int i=0;i<chosen;++i) {
                        write(pixels.data()+i*Refiner::patch_size,Refiner::patch_size);
                        write(rois.data()+i*4,4);
                        write(geo.data()+i*4,4);
                        write(raw[i].box.data(),4);
                        const float bounds[]={float(shape.width),float(shape.height)};
                        write(bounds,2);
                    }
                    continue;
                }
                if(r0_npu) r0_npu->run(pixels.data(),rois.data(),geo.data(),chosen,offsets,timings);
                else r0->run(pixels.data(),rois.data(),geo.data(),chosen,offsets,timings);
                const auto inferred=Clock::now();
                for(int i=0;i<chosen;++i) {
                    ensure(std::all_of(offsets[i].begin(),offsets[i].end(),[](float x){return std::isfinite(x);}),
                           "nonfinite batched R0 output");
                    raw[i].box=R0Geometry::decode(raw[i].box,offsets[i],shape.width,shape.height);
                }
                decode_ms=ms(inferred,Clock::now());
            }
            const auto done=Clock::now();
            unsigned checksum=0;
            for(const auto& detection:raw) {
                checksum+=std::lround(detection.box[0]+detection.box[1]+detection.box[2]+detection.box[3]+detection.score*1e4);
            }
            if(pts>=GST_SECOND) {
                report << pts << ',' << ms(source[0],source[1]) << ',' << ms(source[1],pulled)
                       << ',' << ms(pulled,ready) << ',' << stages[1] << ',' << ms(npu_done,g0_done)
                       << ',' << ms(source[0],g0_done) << ',' << count << ',' << eligible << ',' << chosen
                       << ',' << rgb_ms << ',' << crop_ms << ',' << timings.input_ms << ',' << timings.run_ms
                       << ',' << timings.output_ms << ',' << decode_ms << ',' << ms(g0_done,done)
                       << ',' << ms(source[0],done) << ',' << ms(origin,done) << ',' << checksum << ',' << rga_pixels << '\n';
            }
        }
        ensure(bool(report),"write video trace");
        if(capture) {
            crops.close();
            ensure(bool(crops),"write crop capture");
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
