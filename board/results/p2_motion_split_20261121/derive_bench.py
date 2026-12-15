"""Adapt the previous MPP/LK benchmark, retaining its frame pacing and detector postprocess."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
source = (HERE.parent / 'lk_latency_jrtgKGuG' / 'video_lk.cpp').read_text()
source = source.replace('#include "lk.hpp"', '#include "../lk_latency_jrtgKGuG/lk.hpp"')


def change(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


change('class Detector {', '#include "split_io.hpp"\n\nclass Detector {')
change('    Detector(const char* model, int mask, bool bound) : bound_(bound) {',
       '    Detector(const char* model, int mask, bool bound,const char* suffix) : bound_(bound) {')
change('        ensure(count.n_input == 1 && count.n_output == heads, "expected 1 input and 6 outputs");',
       '''        ensure(count.n_input==1 && count.n_output==(suffix?5:heads),"unexpected prefix/whole outputs");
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
        }''')
change('''            view.logical.index=i;
            check(rknn_query(ctx_.id,RKNN_QUERY_OUTPUT_ATTR,&view.logical,sizeof(view.logical)),"query logical output");''',
       '''            auto& output_context=suffix && i<2 ? p2_ : ctx_;
            const auto index=suffix && i>=2 ? i-1 : i;
            const auto slot=suffix ? (i<2 ? i+2 : i-1) : i+1;
            auto& context=output_context;
            view.logical=tensor_attr(context.id,RKNN_QUERY_OUTPUT_ATTR,index);''')
change('''                rknn_tensor_attr native{};
                native.index=i;
                check(rknn_query(ctx_.id,RKNN_QUERY_NATIVE_OUTPUT_ATTR,&native,sizeof(native)),"query native output");''',
       '''                auto native=tensor_attr(context.id,RKNN_QUERY_NATIVE_OUTPUT_ATTR,index);''')
change('''                bind(i+1,native);
                view.block=native.dims[4];
                view.bytes=static_cast<const std::int8_t*>(ctx_.dma[i+1]->virt_addr);''',
       '''                bind_tensor(context,slot,native);
                output_mems_[i]=context.dma[slot];
                view.block=native.dims[4];
                view.bytes=static_cast<const std::int8_t*>(output_mems_[i]->virt_addr);''')
change('''        }
    }

    void prepare_bgr''',
       '''        }
        if(suffix) split_=std::make_unique<SplitInputs>(ctx_,p2_);
    }

    void prepare_bgr''')
change('    void compare_heads(const Detector& other) const {',
       '''    void prepare_suffix(const cv::Mat& plane) {split_->prepare(plane);}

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

    void compare_heads(const Detector& other) const {''')
change('        for (int i=1;i<=heads;++i) dma_sync(ctx_.dma[i]->fd,phase | DMA_BUF_SYNC_READ);',
       '        for (auto* memory:output_mems_) dma_sync(memory->fd,phase | DMA_BUF_SYNC_READ);')
change('    Context ctx_;\n    RgaHandle dst_;',
       '''    Context ctx_,p2_;
    std::unique_ptr<SplitInputs> split_;
    std::array<rknn_tensor_mem*,heads> output_mems_{};
    RgaHandle dst_;''')
change('    void release() {', '    const cv::Mat& view() const {return y_;}\n    void release() {')
change('class MotionPath {', '#include "residual.hpp"\n\nclass MotionPath {')
change('    LkResult process(GstBuffer* buffer,const Shape& shape,bool bt709) {',
       '    LkResult process(GstBuffer* buffer,const Shape& shape,bool bt709,ResidualPath* half=nullptr) {')
change('''        motion_.step(work,result);
        if(from_y_) yuv_[1-input_slot_].release();
        result.total=ms(start,Clock::now());''',
       '''        motion_.step(work,result);
        result.total=ms(start,Clock::now());
        if(half) half->step_half(work,yuv_[1-input_slot_].view(),shape,result);
        if(from_y_) yuv_[1-input_slot_].release();''')
source = source[:source.index('int main(int argc,char** argv)')]
source += r'''int main(int argc,char** argv) {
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
'''
(HERE / 'video_split.cpp').write_text(source)
