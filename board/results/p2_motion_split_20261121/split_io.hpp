struct NativeLayout {
    rknn_tensor_attr attr{};
    int width=160, channels=0, block=0, row=0;

    NativeLayout(rknn_tensor_attr tensor, int expected_channels) :
        attr(tensor), channels(expected_channels) {
        ensure(attr.type==RKNN_TENSOR_INT8 && attr.size_with_stride>0 && attr.scale>0,
               "expected quantized native input");
        ensure(attr.dims[0]==1,"expected batch one");
        int stored_channels=channels;
        if(attr.fmt==RKNN_TENSOR_NC1HWC2) {
            ensure(attr.n_dims==5 && attr.dims[2]==160 && attr.dims[3]==160,
                   "expected blocked 160x160 tensor");
            block=attr.dims[4];
            stored_channels=attr.dims[1]*block;
        } else if(attr.fmt==RKNN_TENSOR_NHWC) {
            ensure(attr.n_dims==4 && attr.dims[1]==160 && attr.dims[2]==160,
                   "expected NHWC 160x160 tensor");
            stored_channels=attr.dims[3];
        } else {
            ensure(attr.fmt==RKNN_TENSOR_NCHW && attr.n_dims==4 &&
                   attr.dims[2]==160 && attr.dims[3]==160,"expected NCHW 160x160 tensor");
            stored_channels=attr.dims[1];
        }
        ensure(stored_channels>=channels && attr.size_with_stride%(160*stored_channels)==0,
               "unexpected tensor padding");
        row=attr.size_with_stride/(160*stored_channels);
        channels=stored_channels;
        ensure(row>=width,"undersized native stride");
    }

    size_t index(int y,int x,int c) const {
        const size_t cell=y*row+x;
        if(block) return ((c/block)*160*row+cell)*block+c%block;
        if(attr.fmt==RKNN_TENSOR_NHWC) return cell*channels+c;
        return c*160*row+cell;
    }

    bool same_memory(const NativeLayout& other) const {
        return attr.fmt==other.attr.fmt && channels==other.channels && block==other.block &&
               row==other.row && attr.size_with_stride==other.attr.size_with_stride;
    }
};

rknn_tensor_attr tensor_attr(rknn_context context,rknn_query_cmd command,int index) {
    rknn_tensor_attr attr{};
    attr.index=index;
    check(rknn_query(context,command,&attr,sizeof(attr)),"query split tensor");
    return attr;
}

void show_tensor(const char* label,const NativeLayout& layout) {
    const auto& a=layout.attr;
    std::cerr << label << " index=" << a.index << " fmt=" << a.fmt << " dims=";
    for(unsigned i=0;i<a.n_dims;++i) std::cerr << a.dims[i] << ',';
    std::cerr << " stride=" << layout.row << " bytes=" << a.size_with_stride
              << " zp=" << a.zp << " scale=" << a.scale << '\n';
}

void bind_tensor(Context& context,int slot,rknn_tensor_attr attr,rknn_tensor_mem* shared=nullptr) {
    auto*& memory=context.dma[slot];
    memory=shared ? rknn_create_mem_from_fd(context.id,shared->fd,shared->virt_addr,
                                            attr.size_with_stride,shared->offset)
                  : rknn_create_mem(context.id,attr.size_with_stride);
    ensure(memory && memory->virt_addr,"allocate split I/O");
    attr.pass_through=1;
    check(rknn_set_io_mem(context.id,memory,&attr),"bind split I/O");
}

int8_t quantize(float value,const rknn_tensor_attr& attr) {
    return std::clamp(int(std::lround(value/attr.scale))+attr.zp,-128,127);
}

class SplitInputs {
public:
    SplitInputs(Context& front,Context& back) : front_(front), back_(back),
        output_(tensor_attr(front.id,RKNN_QUERY_NATIVE_OUTPUT_ATTR,0),24),
        feature_(tensor_attr(back.id,RKNN_QUERY_NATIVE_INPUT_ATTR,0),24),
        motion_(tensor_attr(back.id,RKNN_QUERY_NATIVE_INPUT_ATTR,1),1) {
        show_tensor("prefix feature output",output_);
        show_tensor("suffix feature input",feature_);
        show_tensor("suffix motion input",motion_);
        bind_tensor(front_,5,output_.attr);
        shared_=output_.same_memory(feature_) && output_.attr.scale==feature_.attr.scale &&
                output_.attr.zp==feature_.attr.zp;
        bind_tensor(back_,0,feature_.attr,shared_?front_.dma[5]:nullptr);
        bind_tensor(back_,1,motion_.attr);
        for(int i=0;i<256;++i) {
            feature_lut_[i]=quantize((i-128-output_.attr.zp)*output_.attr.scale,feature_.attr);
            motion_lut_[i]=quantize(i/255.f,motion_.attr);
        }
        std::cerr << "shared P2 feature DMA-BUF: " << shared_ << '\n';
    }

    void prepare(const cv::Mat& plane) {
        if(!shared_) copy_feature();
        auto* mem=back_.dma[1];
        dma_sync(mem->fd,DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        auto* target=static_cast<int8_t*>(mem->virt_addr);
        std::memset(target,motion_.attr.zp,motion_.attr.size_with_stride);
        for(int y=0;y<160;++y) {
            const auto* values=plane.ptr<uint8_t>(y);
            for(int x=0;x<160;++x) target[motion_.index(y,x,0)]=motion_lut_[values[x]];
        }
        dma_sync(mem->fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    }

private:
    void copy_feature() {
        auto* source_memory=front_.dma[5];
        auto* target_memory=back_.dma[0];
        dma_sync(source_memory->fd,DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        dma_sync(target_memory->fd,DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        const auto* source=static_cast<const int8_t*>(source_memory->virt_addr);
        auto* target=static_cast<int8_t*>(target_memory->virt_addr);
        if(output_.same_memory(feature_)) {
            for(size_t i=0;i<feature_.attr.size_with_stride;++i)
                target[i]=feature_lut_[source[i]+128];
        } else {
            std::memset(target,feature_.attr.zp,feature_.attr.size_with_stride);
            for(int y=0;y<160;++y)
                for(int x=0;x<160;++x)
                    for(int c=0;c<24;++c)
                        target[feature_.index(y,x,c)]=feature_lut_[source[output_.index(y,x,c)]+128];
        }
        dma_sync(target_memory->fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        dma_sync(source_memory->fd,DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    }

    Context& front_;
    Context& back_;
    NativeLayout output_,feature_,motion_;
    bool shared_=false;
    std::array<int8_t,256> feature_lut_{}, motion_lut_{};
};
