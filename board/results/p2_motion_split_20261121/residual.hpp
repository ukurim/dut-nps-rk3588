struct ResidualTimes {
    double luma_ms=0, warp_ms=0, plane_ms=0;
    int nonzero=0;
};

class ResidualPath {
public:
    void step(GstBuffer* buffer,const Shape& shape,const LkResult& motion) {
        const auto start=Clock::now();
        copy_luma(buffer,shape);
        compute(current_,previous_,shape,motion,1.f,ms(start,Clock::now()));
        std::swap(previous_,current_);
    }

    void step_half(const cv::Mat& current,const cv::Mat& previous,const Shape& shape,const LkResult& motion) {
        compute(current,previous,shape,motion,.5f,0);
    }

    const cv::Mat& plane() const {return plane_;}
    const ResidualTimes& times() const {return times_;}
    Point ready() const {return ready_;}

private:
    void compute(const cv::Mat& current,const cv::Mat& previous,const Shape& shape,const LkResult& motion,
                 double translation_scale,double luma_ms) {
        plane_.setTo(0);
        const auto luma_ready=Clock::now();
        auto warp_ready=luma_ready;
        if(!previous.empty()) {
            const auto& a=motion.affine;
            const cv::Matx33d transform(a[0],a[1],a[2]*translation_scale,
                                       a[3],a[4],a[5]*translation_scale,0,0,1);
            if(ones_.size()!=current.size()) ones_=cv::Mat(current.size(),CV_8UC1,cv::Scalar(1));
            cv::warpPerspective(previous,warped_,transform,current.size(),cv::INTER_LINEAR);
            cv::warpPerspective(ones_,valid_,transform,current.size(),cv::INTER_NEAREST);
            warp_ready=Clock::now();
            cv::absdiff(current,warped_,diff_);
            cv::multiply(diff_,valid_,diff_);
            cv::GaussianBlur(diff_,diff_,{5,5},1.5);
            const cv::Rect region(shape.left,shape.top,shape.resized_w,shape.resized_h);
            cv::Mat content=letterbox_(region);
            cv::resize(diff_,content,region.size(),0,0,cv::INTER_LINEAR);
            cv::resize(letterbox_,plane_,{160,160},0,0,cv::INTER_AREA);
        }
        const auto end=Clock::now();
        times_={luma_ms,ms(luma_ready,warp_ready),ms(warp_ready,end),cv::countNonZero(plane_)};
        ready_=Clock::now();
    }

    void copy_luma(GstBuffer* buffer,const Shape& shape) {
        auto* memory=gst_buffer_peek_memory(buffer,0);
        auto* meta=gst_buffer_get_video_meta(buffer);
        ensure(gst_buffer_n_memory(buffer)==1 && gst_is_dmabuf_memory(memory) &&
               meta && meta->n_planes==2 && meta->stride[0]>=shape.width && meta->offset[0]==0,
               "expected NV12 DMA-BUF for residual");
        const int fd=gst_dmabuf_memory_get_fd(memory);
        GstMapInfo map{};
        ensure(gst_memory_map(memory,&map,GST_MAP_READ),"map source luma");
        dma_sync(fd,DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        try {
            ensure(map.size>=size_t(meta->stride[0])*shape.height,"truncated luma");
            const cv::Mat y(shape.height,shape.width,CV_8UC1,map.data,meta->stride[0]);
            y.copyTo(current_);
        } catch (...) {
            dma_sync(fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
            gst_memory_unmap(memory,&map);
            throw;
        }
        dma_sync(fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        gst_memory_unmap(memory,&map);
    }

    cv::Mat current_,previous_,ones_,warped_,valid_,diff_;
    cv::Mat plane_=cv::Mat::zeros(160,160,CV_8UC1);
    cv::Mat letterbox_=cv::Mat::zeros(side,side,CV_8UC1);
    ResidualTimes times_;
    Point ready_{};
};
