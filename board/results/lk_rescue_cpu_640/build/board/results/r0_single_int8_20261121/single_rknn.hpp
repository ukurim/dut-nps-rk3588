#pragma once

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

class SingleRknn {
public:
    SingleRknn(const char* model, int mask, bool profile=false) {
        try {
            const auto flags=profile?RKNN_FLAG_COLLECT_PERF_MASK:0;
            r0_check(rknn_init(&ctx_,const_cast<char*>(model),0,flags,nullptr),"single R0 init");
            r0_check(rknn_set_core_mask(ctx_,static_cast<rknn_core_mask>(mask)),"single R0 mask");
            rknn_input_output_num count{};
            r0_check(rknn_query(ctx_,RKNN_QUERY_IN_OUT_NUM,&count,sizeof(count)),"single R0 count");
            if(count.n_input!=3||count.n_output!=1) throw std::runtime_error("unexpected single R0 tensor count");
            rknn_tensor_attr output{};
            r0_check(rknn_query(ctx_,RKNN_QUERY_OUTPUT_ATTR,&output,sizeof(output)),"single R0 output info");
            if(!output.n_elems||output.n_elems%4) throw std::runtime_error("invalid single R0 output extent");
            batch_=output.n_elems/4;
            padded_offsets_.resize(batch_);
            for(unsigned i=0;i<count.n_input;++i) {
                rknn_tensor_attr attr{};
                attr.index=i;
                r0_check(rknn_query(ctx_,RKNN_QUERY_INPUT_ATTR,&attr,sizeof(attr)),"single R0 input info");
                const auto name=std::find(names_.begin(),names_.end(),attr.name);
                if(name==names_.end()) throw std::runtime_error(std::string("unknown single R0 input ")+attr.name);
                const auto slot=std::distance(names_.begin(),name);
                if(attr.n_elems!=batch_*extents_[slot]) throw std::runtime_error("invalid single R0 input extent");
                positions_[i]=slot;
                padded_inputs_[slot].resize(attr.n_elems);
                inputs_[i].index=i;
                inputs_[i].size=attr.n_elems*sizeof(float);
                inputs_[i].type=RKNN_TENSOR_FLOAT32;
                inputs_[i].fmt=slot==0?RKNN_TENSOR_NCHW:attr.fmt;
                std::cerr<<"R0 input "<<i<<' '<<attr.name<<" type="<<get_type_string(attr.type)
                         <<" format="<<get_format_string(attr.fmt)<<" zp="<<attr.zp<<" scale="<<attr.scale<<'\n';
            }
            std::cerr<<"R0 batch="<<batch_<<" core_mask="<<mask<<" output type="<<get_type_string(output.type)
                     <<" zp="<<output.zp<<" scale="<<output.scale<<'\n';
        } catch(...) {
            if(ctx_) rknn_destroy(ctx_);
            throw;
        }
    }
    ~SingleRknn() {if(ctx_) rknn_destroy(ctx_);}
    SingleRknn(const SingleRknn&)=delete;
    SingleRknn& operator=(const SingleRknn&)=delete;

    void write_profile(std::ostream& stream) const {
        rknn_perf_detail result{};
        rknn_perf_run run{};
        r0_check(rknn_query(ctx_,RKNN_QUERY_PERF_DETAIL,&result,sizeof(result)),"single R0 perf detail");
        r0_check(rknn_query(ctx_,RKNN_QUERY_PERF_RUN,&run,sizeof(run)),"single R0 perf duration");
        stream<<"run_duration_us "<<run.run_duration<<'\n';
        if(result.perf_data) stream.write(result.perf_data,result.data_len);
    }

    void run(float* pixels,float* roi,float* geo,int n,std::vector<Refiner::Box>& out,Refiner::Timing& timing) {
        using Clock=std::chrono::steady_clock;
        auto ms=[](Clock::time_point a,Clock::time_point b) {
            return std::chrono::duration<double,std::milli>(b-a).count();
        };
        const std::array<float*,3> arrays{pixels,roi,geo};
        for(size_t begin=0;begin<size_t(n);begin+=batch_) {
            const auto start=Clock::now();
            const auto size=std::min(batch_,size_t(n)-begin);
            for(size_t i=0;i<inputs_.size();++i) {
                const auto slot=positions_[i], stride=extents_[slot];
                auto* data=arrays[slot]+begin*stride;
                if(size<batch_) {
                    auto& padded=padded_inputs_[slot];
                    std::copy_n(data,size*stride,padded.data());
                    for(size_t pad=size;pad<batch_;++pad)
                        std::copy_n(data+(size-1)*stride,stride,padded.data()+pad*stride);
                    data=padded.data();
                }
                inputs_[i].buf=data;
            }
            r0_check(rknn_inputs_set(ctx_,inputs_.size(),inputs_.data()),"single R0 inputs_set");
            const auto ready=Clock::now();
            r0_check(rknn_run(ctx_,nullptr),"single R0 run");
            const auto ran=Clock::now();
            rknn_output output{};
            output.want_float=1;
            output.is_prealloc=1;
            output.buf=size==batch_?out.data()+begin:padded_offsets_.data();
            output.size=batch_*sizeof(Refiner::Box);
            r0_check(rknn_outputs_get(ctx_,1,&output,nullptr),"single R0 outputs_get");
            r0_check(rknn_outputs_release(ctx_,1,&output),"single R0 release output");
            if(size<batch_) std::copy_n(padded_offsets_.data(),size,out.data()+begin);
            timing.input_ms+=ms(start,ready);
            timing.run_ms+=ms(ready,ran);
            timing.output_ms+=ms(ran,Clock::now());
        }
    }

private:
    const std::array<std::string,3> names_{"pixels","roi","geo"};
    const std::array<size_t,3> extents_{Refiner::patch_size,4,4};
    rknn_context ctx_{};
    size_t batch_=0;
    std::array<size_t,3> positions_{};
    std::array<rknn_input,3> inputs_{};
    std::array<std::vector<float>,3> padded_inputs_;
    std::vector<Refiner::Box> padded_offsets_;
};
