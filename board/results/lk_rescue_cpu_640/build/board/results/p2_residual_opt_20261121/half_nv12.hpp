#pragma once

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
