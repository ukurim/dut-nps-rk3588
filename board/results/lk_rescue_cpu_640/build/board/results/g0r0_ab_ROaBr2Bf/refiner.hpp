#pragma once

#include "rknn_api.h"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

inline void r0_check(int code, const char* name) {
    if (code != RKNN_SUCC) throw std::runtime_error(std::string(name)+" rc="+std::to_string(code));
}

class Refiner {
public:
    static constexpr size_t edge = 96;
    static constexpr size_t patch_size = 4*edge*edge;
    static constexpr size_t input_size = 2*patch_size+2*5+4;
    using Inputs = std::array<float, input_size>;
    using Box = std::array<float,4>;
    struct Timing {double input_ms=0, run_ms=0, output_ms=0;};

    explicit Refiner(const char* model, int mask) {
        try {
            r0_check(rknn_init(&ctx_,const_cast<char*>(model),0,0,nullptr),"R0 init");
            r0_check(rknn_set_core_mask(ctx_,static_cast<rknn_core_mask>(mask)),"R0 set core mask");
            rknn_input_output_num count{};
            r0_check(rknn_query(ctx_,RKNN_QUERY_IN_OUT_NUM,&count,sizeof(count)),"R0 query count");
            if (count.n_input!=5 || count.n_output!=1) throw std::runtime_error("Unexpected R0 tensor count");
            for (unsigned i=0;i<count.n_input;++i) {
                rknn_tensor_attr attr{};
                attr.index=i;
                r0_check(rknn_query(ctx_,RKNN_QUERY_INPUT_ATTR,&attr,sizeof(attr)),"R0 query input");
                const std::array<std::string,5> original{"detail_patches","context_patches","detail_rois","context_rois","geo_features"};
                size_t output_slot=0;
                while (output_slot<original.size() && original[output_slot]!=attr.name) ++output_slot;
                if (output_slot==original.size()) throw std::runtime_error(std::string("Unknown R0 input ")+attr.name);
                const std::array<unsigned,5> sizes{patch_size,patch_size,5,5,4};
                if (attr.n_elems!=sizes[output_slot]) throw std::runtime_error("Unexpected R0 input extent");
                const std::array<size_t,5> starts{0,patch_size,2*patch_size,2*patch_size+5,2*patch_size+10};
                starts_[i]=starts[output_slot];
                inputs_[i].index=i;
                inputs_[i].size=sizes[output_slot]*sizeof(float);
                inputs_[i].type=RKNN_TENSOR_FLOAT32;
                inputs_[i].fmt=output_slot<2 ? RKNN_TENSOR_NCHW : attr.fmt;
                std::fprintf(stderr,"R0 input %u %s %s %u elems\n",i,attr.name,get_format_string(attr.fmt),attr.n_elems);
            }
            rknn_tensor_attr out{};
            r0_check(rknn_query(ctx_,RKNN_QUERY_OUTPUT_ATTR,&out,sizeof(out)),"R0 query output");
            if (out.n_elems!=4) throw std::runtime_error("Unexpected R0 output size");
        } catch (...) {
            if(ctx_) rknn_destroy(ctx_);
            throw;
        }
    }
    ~Refiner() { if(ctx_) rknn_destroy(ctx_); }
    Refiner(const Refiner&) = delete;
    Refiner& operator=(const Refiner&) = delete;

    Box run(Inputs& input, Timing& timing) {
        using Clock=std::chrono::steady_clock;
        const auto begin=Clock::now();
        for(size_t i=0;i<inputs_.size();++i) inputs_[i].buf=input.data()+starts_[i];
        r0_check(rknn_inputs_set(ctx_,unsigned(inputs_.size()),inputs_.data()),"R0 inputs_set");
        const auto submitted=Clock::now();
        r0_check(rknn_run(ctx_,nullptr),"R0 run");
        const auto ran=Clock::now();
        Box result{};
        rknn_output output{};
        output.want_float=1;
        output.is_prealloc=1;
        output.buf=result.data();
        output.size=sizeof(result);
        r0_check(rknn_outputs_get(ctx_,1,&output,nullptr),"R0 outputs_get");
        r0_check(rknn_outputs_release(ctx_,1,&output),"R0 outputs_release");
        const auto read=Clock::now();
        timing.input_ms+=std::chrono::duration<double,std::milli>(submitted-begin).count();
        timing.run_ms+=std::chrono::duration<double,std::milli>(ran-submitted).count();
        timing.output_ms+=std::chrono::duration<double,std::milli>(read-ran).count();
        return result;
    }

private:
    rknn_context ctx_{};
    std::array<rknn_input,5> inputs_{};
    std::array<size_t,5> starts_{};
};
