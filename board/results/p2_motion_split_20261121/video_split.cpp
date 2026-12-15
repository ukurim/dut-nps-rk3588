#include "../lk_latency_jrtgKGuG/lk.hpp"
#include "../g0r0_ab_ROaBr2Bf/refiner.hpp"
#include <future>
#include <condition_variable>
#include <thread>
#include <stddef.h>
#include "rknn_api.h"
#include "dma_alloc.h"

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

#include "split_io.hpp"

class Detector {
public:
    Detector(const char* model, int mask, bool bound,const char* suffix) : bound_(bound) {
        check(rknn_init(&ctx_.id, const_cast<char*>(model), 0, 0, nullptr), "rknn_init");
        check(rknn_set_core_mask(ctx_.id, static_cast<rknn_core_mask>(mask)), "rknn_set_core_mask");
        rknn_sdk_version sdk{};
        check(rknn_query(ctx_.id,RKNN_QUERY_SDK_VERSION,&sdk,sizeof(sdk)),"query version");
        std::cerr << "runtime " << sdk.api_version << " driver " << sdk.drv_version << " mask=" << mask << '\n';
        rknn_input_output_num count{};
        check(rknn_query(ctx_.id,RKNN_QUERY_IN_OUT_NUM,&count,sizeof(count)),"query tensor count");
        ensure(count.n_input==1 && count.n_output==(suffix?5:heads),"unexpected prefix/whole outputs");
        if(suffix) {
            ensure(bound,"split model requires bound I/O");
            check(rknn_init(&p2_.id,const_cast<char*>(suffix),0,0,nullptr),"init P2 context");
            check(rknn_set_core_mask(p2_.id,static_cast<rknn_core_mask>(mask)),"set P2 core mask");
            const auto io=[](rknn_context context) {
                rknn_input_output_num value{};
                check(rknn_query(context,RKNN_QUERY_IN_OUT_NUM,&value,sizeof(value)),"query suffix I/O count");
                return value;
            }(p2_.id);
            ensure(io.n_input==2 && io.n_output==2,"unexpected suffix I/O");
        }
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
            auto& output_context=suffix && i<2 ? p2_ : ctx_;
            const auto index=suffix && i>=2 ? i-1 : i;
            const auto slot=suffix ? (i<2 ? i+2 : i-1) : i+1;
            auto& context=output_context;
            view.logical=tensor_attr(context.id,RKNN_QUERY_OUTPUT_ATTR,index);
            view.grid=(side/4)>>(i/2);
            view.channels=i%2?1:64;
            ensure(view.logical.type==RKNN_TENSOR_INT8 && view.logical.fmt==RKNN_TENSOR_NCHW &&
                   view.logical.n_dims==4 && view.logical.dims[0]==1 &&
                   view.logical.dims[1]==unsigned(view.channels) &&
                   view.logical.dims[2]==unsigned(view.grid) && view.logical.dims[3]==unsigned(view.grid),
                   "unexpected logical output");
            if (bound_) {
                auto native=tensor_attr(context.id,RKNN_QUERY_NATIVE_OUTPUT_ATTR,index);
                ensure(native.type==RKNN_TENSOR_INT8 && native.fmt==RKNN_TENSOR_NC1HWC2 &&
                       native.n_dims==5 && native.dims[0]==1 && native.dims[2]==unsigned(view.grid) &&
                       native.dims[3]==unsigned(view.grid) && native.size==native.size_with_stride &&
                       native.size==native.dims[1]*native.dims[2]*native.dims[3]*native.dims[4] &&
                       native.zp==view.logical.zp && native.scale==view.logical.scale,
                       "unsupported native output layout");
                bind_tensor(context,slot,native);
                output_mems_[i]=context.dma[slot];
                view.block=native.dims[4];
                view.bytes=static_cast<const std::int8_t*>(output_mems_[i]->virt_addr);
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
        if(suffix) split_=std::make_unique<SplitInputs>(ctx_,p2_);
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

    void prepare_suffix(const cv::Mat& plane) {split_->prepare(plane);}

    double infer_suffix() {
        const auto start=Clock::now();
        check(rknn_run(p2_.id,nullptr),"rknn_run suffix");
        return ms(start,Clock::now());
    }

    uint64_t suffix_checksum() const {
        uint64_t hash=14695981039346656037ULL;
        for(int i=0;i<2;++i) {
            const auto fd=output_mems_[i]->fd;
            const auto& head=outputs_[i];
            dma_sync(fd,DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
            for(int cell=0;cell<head.grid*head.grid;++cell)
                for(int c=0;c<head.channels;++c) {
                    hash^=uint8_t(head.at(cell,c));
                    hash*=1099511628211ULL;
                }
            dma_sync(fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        }
        return hash;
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
        for (auto* memory:output_mems_) dma_sync(memory->fd,phase | DMA_BUF_SYNC_READ);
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
    Context ctx_,p2_;
    std::unique_ptr<SplitInputs> split_;
    std::array<rknn_tensor_mem*,heads> output_mems_{};
    RgaHandle dst_;
    const bool bound_;
    std::array<Head,heads> outputs_;
    std::vector<std::uint8_t> input_copy_;
    std::uint8_t* input_=nullptr;
    cv::Mat rgb_,resized_,cached_bgr_;
};

struct Trace {
    std::mutex lock;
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
        if (probe.trace->times.size()>512) probe.trace->times.erase(probe.trace->times.begin());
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
    void open(const std::string& file,bool dma,bool realtime) {
        ensure(file.find_first_of("\"\\\n") == std::string::npos, "unsupported video path");
        const std::string format=dma ? "NV12" : "BGR";
        const std::string command="filesrc location=\""+file+"\" ! qtdemux ! h264parse ! identity sync="+
            (realtime?"true":"false")+" ! mppvideodec name=decoder arm-afbc=false format="+format+
            " ! video/x-raw"+(dma?std::string("(memory:DMABuf)"):"")+",format="+format+
            " ! appsink name=frames sync=false max-buffers=1 drop="+(realtime?"true":"false");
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


class HalfNv12 {
public:
    HalfNv12()=default;
    HalfNv12(const HalfNv12&)=delete;
    HalfNv12& operator=(const HalfNv12&)=delete;
    ~HalfNv12() {
        if(locked_) {
            dma_buf_sync state{DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ};
            ioctl(fd_, DMA_BUF_IOCTL_SYNC, &state);
        }
        if(dst_.handle) {
            releasebuffer_handle(dst_.handle);
            dst_.handle=0;
        }
        if(fd_>=0) dma_buf_free(bytes_,&fd_,address_);
    }
    cv::Mat capture(GstBuffer* buffer,const Shape& shape) {
        const int width=shape.width/2, height=shape.height/2;
        ensure(width%16==0 && height%2==0,"unsupported half NV12 shape");
        ensure(!locked_,"attempted to reuse a CPU-owned luma buffer");
        if(fd_<0) {
            bytes_=size_t(width)*height*3/2;
            check(dma_buf_alloc(DMA_HEAP_DMA32_PATH,bytes_,&fd_,&address_),"allocate half NV12");
            dst_.handle=importbuffer_fd(fd_,bytes_);
            ensure(dst_.handle,"import half NV12");
            y_=cv::Mat(height,width,CV_8UC1,address_);
        }
        ensure(y_.cols==width && y_.rows==height,"resolution changed");
        auto* memory=gst_buffer_peek_memory(buffer,0);
        const auto* meta=gst_buffer_get_video_meta(buffer);
        ensure(meta && meta->offset[0]==0 && meta->n_planes==2 && meta->stride[0]>0 &&
            meta->stride[0]==meta->stride[1] && meta->offset[1]%meta->stride[0]==0 &&
            gst_buffer_n_memory(buffer)==1 && gst_is_dmabuf_memory(memory),"unexpected source NV12");
        RgaHandle src{importbuffer_fd(gst_dmabuf_memory_get_fd(memory),memory->size)};
        ensure(src.handle,"import source NV12");
        const auto from=wrapbuffer_handle(src.handle,shape.width,shape.height,RK_FORMAT_YCbCr_420_SP,
                                         meta->stride[0],meta->offset[1]/meta->stride[0]);
        const auto to=wrapbuffer_handle(dst_.handle,width,height,RK_FORMAT_YCbCr_420_SP);
        const auto status=improcess(from,to,{},{},{},{},-1,nullptr,nullptr,IM_SYNC);
        if(status!=IM_STATUS_SUCCESS && status!=IM_STATUS_NOERROR)
            throw std::runtime_error(std::string("half NV12 resize: ")+imStrError(status));
        dma_sync(fd_, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        locked_=true;
        return y_;
    }
    const cv::Mat& view() const {return y_;}
    void release() {
        if(locked_) {
            dma_sync(fd_, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
            locked_=false;
        }
    }
private:
    int fd_=-1;
    bool locked_=false;
    size_t bytes_=0;
    void* address_=nullptr;
    cv::Mat y_;
    RgaHandle dst_;
};

#include "residual.hpp"

class MotionPath {
public:
    MotionPath(bool y,bool cadence):from_y_(y),motion_(cadence) {}
    LkResult process(GstBuffer* buffer,const Shape& shape,bool bt709,ResidualPath* half=nullptr) {
        const auto start=Clock::now();
        LkResult result;
        input_slot_=1-input_slot_;
        cv::Mat work;
        if(from_y_) {
            work=yuv_[input_slot_].capture(buffer,shape);
            result.source_rga=ms(start,Clock::now());
        } else {
            const auto& rgb=rgb_.convert(buffer,shape,bt709,{});
            const auto converted=Clock::now();
            result.source_rga=ms(start,converted);
            cv::cvtColor(rgb,gray_,cv::COLOR_RGB2GRAY);
            rgb_.end_cpu_access();
            const auto gray_ready=Clock::now();
            result.gray=ms(converted,gray_ready);
            cv::resize(gray_,cpu_[input_slot_],{shape.width/2,shape.height/2});
            result.resize=ms(gray_ready,Clock::now());
            work=cpu_[input_slot_];
        }
        motion_.step(work,result);
        result.total=ms(start,Clock::now());
        if(half) half->step_half(work,yuv_[1-input_slot_].view(),shape,result);
        if(from_y_) yuv_[1-input_slot_].release();
        return result;
    }
private:
    const bool from_y_;
    LkMotion motion_;
    OriginalRgb rgb_;
    cv::Mat gray_;
    std::array<cv::Mat,2> cpu_;
    std::array<HalfNv12,2> yuv_;
    int input_slot_=0;
};

class MotionWorker {
public:
    MotionWorker():thread_([this]{loop();}) {}
    ~MotionWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_=true;
        }
        signal_.notify_one();
        thread_.join();
    }
    template<class Task>
    std::future<LkResult> submit(Task task) {
        std::packaged_task<LkResult()> next(std::move(task));
        auto results=next.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ensure(!next_.valid(),"overlapping LK dispatch");
            next_=std::move(next);
        }
        signal_.notify_one();
        return results;
    }
private:
    void loop() {
        while(true) {
            std::packaged_task<LkResult()> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                signal_.wait(lock,[this]{return stop_||next_.valid();});
                if(!next_.valid()) return;
                job=std::move(next_);
            }
            job();
        }
    }
    std::mutex mutex_;
    std::condition_variable signal_;
    bool stop_=false;
    std::packaged_task<LkResult()> next_;
    std::thread thread_;
};

} // namespace

int main(int argc,char** argv) {
    try {
        ensure(argc==9,"usage: video_split MODEL_A MODEL_B_OR_DASH VIDEO MODE THREADS END_S OUT.csv MASK");
        const std::string mode=argv[4];
        const bool base=mode=="base", verify=mode=="verify", half=mode=="parallel_half";
        const bool parallel=mode=="parallel"||verify||half;
        ensure(base||parallel||mode=="serial","unsupported mode");
        const int seconds=std::stoi(argv[6]);
        cv::setNumThreads(std::stoi(argv[5]));
        gst_init(nullptr,nullptr);
        Detector detector(argv[1],std::stoi(argv[8]),true,base?nullptr:argv[2]);
        MotionPath lk(true,true);
        ResidualPath residual;
        auto worker=parallel?std::make_unique<MotionWorker>():nullptr;
        Pipeline pipeline;
        pipeline.open(argv[3],true,true);
        std::ofstream csv(argv[7]);
        ensure(bool(csv),"open split trace");
        csv << "pts_ns,previous_pts_ns,decode_ms,age_ms,prepare_ms,npu_front_ms,npu_back_ms,"
               "bridge_ms,wait_ms,post_ms,lk_total_ms,corners_ms,lk_track_ms,luma_copy_ms,"
               "warp_ms,residual_plane_ms,motion_ms,total_ms,result_ms,residual_pixels,"
               "corners_reused,boxes,boxes_checksum,zero_residual_changed\n";
        csv << std::fixed << std::setprecision(8);
        std::vector<Detection> detections;
        detections.reserve(300);
        const auto origin=Clock::now();
        GstClockTime previous_pts=GST_CLOCK_TIME_NONE;
        const cv::Mat zero_plane=cv::Mat::zeros(160,160,CV_8UC1);
        int verified=0, changed=0;
        while (true) {
            std::unique_ptr<GstSample,decltype(&gst_sample_unref)> sample(
                gst_app_sink_try_pull_sample(pipeline.sink,3*GST_SECOND),gst_sample_unref);
            ensure(bool(sample),"MPP appsink timed out");
            const auto pulled=Clock::now();
            auto* buffer=gst_sample_get_buffer(sample.get());
            const auto pts=GST_BUFFER_PTS(buffer);
            ensure(GST_CLOCK_TIME_IS_VALID(pts),"invalid PTS");
            if(pts>=GstClockTime(seconds)*GST_SECOND) break;
            const auto timestamps=pipeline.timings(pts);
            GstVideoInfo info{};
            ensure(gst_video_info_from_caps(&info,gst_sample_get_caps(sample.get())),"parse video caps");
            const auto shape=letterbox(GST_VIDEO_INFO_WIDTH(&info),GST_VIDEO_INFO_HEIGHT(&info));
            const bool bt709=info.colorimetry.matrix==GST_VIDEO_COLOR_MATRIX_BT709;
            LkResult motion;
            std::future<LkResult> pending;
            if(parallel) {
                std::shared_ptr<GstBuffer> held(gst_buffer_ref(buffer),gst_buffer_unref);
                pending=worker->submit([&lk,&residual,held,shape,bt709,half] {
                    const auto result=lk.process(held.get(),shape,bt709,half?&residual:nullptr);
                    if(!half) residual.step(held.get(),shape,result);
                    return result;
                });
            } else if(!base) {
                motion=lk.process(buffer,shape,bt709);
                residual.step(buffer,shape,motion);
            }
            const auto prep_start=Clock::now();
            detector.prepare_dma(buffer,shape,bt709);
            const auto prepared=Clock::now();
            const double front=detector.infer()[1];
            const auto front_ready=Clock::now();
            if(parallel) motion=pending.get();
            const auto both_ready=Clock::now();
            auto bridged=both_ready;
            double back=0;
            if(!base) {
                detector.prepare_suffix(residual.plane());
                bridged=Clock::now();
                back=detector.infer_suffix();
            }
            const auto inferred=Clock::now();
            detector.sync_outputs(DMA_BUF_SYNC_START);
            detections.clear();
            const auto detection=detector.detect(shape,detections);
            detector.sync_outputs(DMA_BUF_SYNC_END);
            const auto result=Clock::now();
            const auto& residual_times=residual.times();
            bool influenced=false;
            if(verify && pts>=GST_SECOND && residual_times.nonzero>0) {
                const auto real_hash=detector.suffix_checksum();
                detector.prepare_suffix(zero_plane);
                detector.infer_suffix();
                influenced=detector.suffix_checksum()!=real_hash;
                ++verified;
                changed+=influenced;
            }
            if(pts>=GST_SECOND) {
                csv << pts << ',' << previous_pts << ',' << ms(timestamps[0],timestamps[1]) << ','
                    << ms(timestamps[1],pulled) << ',' << ms(prep_start,prepared) << ','
                    << front << ',' << back << ',' << ms(both_ready,bridged) << ','
                    << (parallel?ms(front_ready,both_ready):0) << ',' << ms(inferred,result) << ','
                    << motion.total << ',' << motion.corners << ',' << motion.lk << ','
                    << residual_times.luma_ms << ',' << residual_times.warp_ms << ','
                    << residual_times.plane_ms << ',' << (base?0:ms(pulled,residual.ready())) << ','
                    << ms(timestamps[0],result) << ',' << ms(origin,result) << ','
                    << residual_times.nonzero << ',' << motion.reused << ',' << detection.count << ','
                    << detection.checksum << ',' << influenced << '\n';
            }
            previous_pts=pts;
            if(verify && verified==12) break;
        }
        if(verify) {
            std::cerr << "P2 changed on " << changed << " of " << verified << " zero-vs-real input checks\n";
            ensure(verified==12 && changed==verified,"motion input sensitivity check failed");
        }
        ensure(bool(csv),"write split trace");
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
