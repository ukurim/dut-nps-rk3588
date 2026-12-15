#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {
// The same vertical-then-horizontal rounded 2:1 reduction as UAVSwarm
// rgb_input_fusion_640/pack.cpp. Write normalized half values in the final pass.
inline float16x8_t normalize(uint8x8_t bytes) {
    const auto words = vmovl_u8(bytes);
    const auto lo = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(words))), 1.0f / 255.f);
    const auto hi = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(words))), 1.0f / 255.f);
    return vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
}

float dfl(const __fp16* bins, int step) {
    float values[16], high = -INFINITY;
    for (int i = 0; i < 16; ++i) {
        values[i] = bins[i * step];
        high = std::max(high, values[i]);
    }
    float sum = 0, weighted = 0;
    for (int i = 0; i < 16; ++i) {
        const float v = std::exp(values[i] - high);
        sum += v;
        weighted += i * v;
    }
    return weighted / sum;
}
}

extern "C" void dut_pack_rgb2(const uint8_t* src, size_t src_step, __fp16* dst, int dst_step,
                              int width, int height, const __fp16* lut) {
    for (int y = 0; y < height; ++y) {
        const auto* row = src + 2 * y * src_step;
        const auto* next = row + src_step;
        auto* out = dst + y * dst_step;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            const auto a = vld3q_u8(row + 6*x);
            const auto b = vld3q_u8(next + 6*x);
            float16x8x3_t packed;
            for (int c = 0; c < 3; ++c) {
                auto vertical = vrhaddq_u8(a.val[c], b.val[c]);
                packed.val[c] = normalize(vrshrn_n_u16(vpaddlq_u8(vertical), 1));
            }
            vst3q_f16(out + 3*x, packed);
        }
        for (; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                const int i = 6*x+c;
                const int left = (row[i]+next[i]+1)>>1;
                const int right = (row[i+3]+next[i+3]+1)>>1;
                out[3*x+c] = lut[(left+right+1)>>1];
            }
        }
    }
}

// C8 layout and sparse class gate adapted from NPS rear_io/gather.cpp.
// DUT cls values already are probabilities. Preserve increasing cell order.
extern "C" int dut_candidates(const __fp16* reg, const __fp16* cls, int side, int stride,
                              int reg_w, int reg_h, int cls_w, int lanes, float threshold,
                              double* out) {
    const int cells = side * side;
    int count = 0;
    for (int i = 0; i < cells; ++i) {
        const int x = i % side, y = i / side;
        const float score = cls[lanes ? (y * cls_w + x) * lanes : i];
        if (!std::isfinite(score) || score < 0.f || score > 1.f) return -1;
        if (score <= threshold) continue;
        float distance[4];
        if (lanes) {
            const int plane = reg_w * reg_h * lanes;
            const auto* pixel = reg + (y * reg_w + x) * lanes;
            __fp16 values[16];
            for (int axis = 0; axis < 4; ++axis) {
                for (int j = 0; j < 16; ++j) {
                    int c = axis * 16 + j;
                    values[j] = pixel[c / lanes * plane + c % lanes];
                }
                distance[axis] = dfl(values, 1);
            }
        } else {
            for (int axis = 0; axis < 4; ++axis)
                distance[axis] = dfl(reg + axis * 16 * cells + i, cells);
        }
        *out++ = (x + .5 - distance[0]) * stride;
        *out++ = (y + .5 - distance[1]) * stride;
        *out++ = (distance[0] + distance[2]) * stride;
        *out++ = (distance[1] + distance[3]) * stride;
        *out++ = score;
        ++count;
    }
    return count;
}

extern "C" void dut_gather(const __fp16* reg, const __fp16* cls, int side, int reg_w, int reg_h,
                           int cls_w, int lanes, float threshold, __fp16* out_reg, __fp16* out_cls) {
    const int cells = side * side, plane = reg_w * reg_h * lanes;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const int i = y * side + x;
            out_cls[i] = cls[(y * cls_w + x) * lanes];
            if (static_cast<float>(out_cls[i]) <= threshold) continue;
            const auto* pixel = reg + (y * reg_w + x) * lanes;
            for (int c = 0; c < 64; ++c)
                out_reg[c * cells + i] = pixel[c / lanes * plane + c % lanes];
        }
    }
}
