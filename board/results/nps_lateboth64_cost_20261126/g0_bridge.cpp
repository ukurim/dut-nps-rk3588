#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

static inline float16x8_t dequant8(int8x8_t src, int zp, float scale) {
    // RKNN's ordinary float output uses fma(code,scale,float(-zero_point*scale)).
    // In particular, the zero code can yield a signed, nonzero half subnormal.
    const int16x8_t codes = vmovl_s8(src);
    const auto bias = vdupq_n_f32(float(-zp)*scale);
    const float32x4_t left = vfmaq_n_f32(bias,vcvtq_f32_s32(vmovl_s16(vget_low_s16(codes))),scale);
    const float32x4_t right= vfmaq_n_f32(bias,vcvtq_f32_s32(vmovl_s16(vget_high_s16(codes))),scale);
    return vcombine_f16(vcvt_f16_f32(left), vcvt_f16_f32(right));
}

// [C/16, H*W, 16] producer -> [C/8, H*W, 8] consumer in one traversal.
extern "C" void pack_feature(const int8_t* src, __fp16* dst, int channels, int cells, int zp, float scale) {
    for(int block=0;block<channels/8;++block) {
        const auto* group=src+(block/2)*cells*16+(block%2)*8;
        auto* out=dst+block*cells*8;
        if (channels%16 && block==channels/8-1) {
            // For the eight-channel tail the ordinary SDK loop uses (code-zp)*scale.
            for(int i=0;i<cells;++i) {
                const int16x8_t diff=vsubq_s16(vmovl_s8(vld1_s8(group+i*16)),vdupq_n_s16(zp));
                const auto a=vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(diff))),scale);
                const auto b=vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(diff))),scale);
                vst1q_f16(out+i*8,vcombine_f16(vcvt_f16_f32(a),vcvt_f16_f32(b)));
            }
        } else {
            for(int i=0;i<cells;++i)
                vst1q_f16(out+i*8,dequant8(vld1_s8(group+i*16),zp,scale));
        }
    }
}

extern "C" void pack_residual_half(const uint8_t* plane, __fp16* dst, const __fp16* lut, int size) {
    for(int i=0;i<size;++i) dst[i]=lut[plane[i]];
}
extern "C" void pack_residual_int8(const uint8_t* plane, int8_t* dst, const int8_t* lut, int size) {
    for(int i=0;i<size;++i) dst[i]=lut[plane[i]];
}

// Same DFL decode and class gate as the deployed decode_level, using float16 input logits.
extern "C" void decode_half(const __fp16* reg,const __fp16* cls,int side,int stride,float* decoded,int offset) {
    const int cells=side*side, total=33600;
    constexpr float threshold=.005f;
    const float threshold_logit=std::log(threshold/(1.f-threshold));
    for(int i=0;i<cells;++i) {
        const float logit=cls[i];
        const int pos=offset+i;
        if(logit<threshold_logit) {
            decoded[4*total+pos]=0.f;
            continue;
        }
        const float score=1.f/(1.f+std::exp(-logit));
        decoded[4*total+pos]=score;
        if(score<=threshold) continue;
        float d[4];
        for(int axis=0;axis<4;++axis) {
            auto* base=reg+16*axis*cells+i;
            float high=base[0];
            for(int k=1;k<16;++k) high=std::max(high,(float)base[k*cells]);
            float sum=0,weighted=0;
            for(int k=0;k<16;++k) {
                const float v=std::exp((float)base[k*cells]-high);
                sum+=v; weighted+=k*v;
            }
            d[axis]=weighted/sum;
        }
        const float x=i%side+.5f,y=i/side+.5f;
        const float x0=x-d[0],y0=y-d[1],x1=x+d[2],y1=y+d[3];
        decoded[pos]=(x0+x1)*(.5f*stride);
        decoded[total+pos]=(y0+y1)*(.5f*stride);
        decoded[2*total+pos]=(x1-x0)*stride;
        decoded[3*total+pos]=(y1-y0)*stride;
    }
}
