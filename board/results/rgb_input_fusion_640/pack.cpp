#include <arm_neon.h>
#include <cstdint>

// Both pointers start at the top-left of their ROI. Steps are in bytes.
extern "C" void pack_integer_rgb(const uint8_t* src, int src_step, uint8_t* dst,
                                 int dst_step, int width, int height, int factor) {
    const uint8x8_t sign8 = vdup_n_u8(128);
    const uint8x16_t sign = vdupq_n_u8(128);
    const uint8_t index_bytes[] = {1,4,7,10,13,16,19,22,25,28,31,34,37,40,43,46};
    const uint8x16_t indices = vld1q_u8(index_bytes);
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = src + (factor*y + (factor==3))*src_step;
        uint8_t* out = dst + y*dst_step;
        int x = 0;
        if (factor == 1) {
            int i = 0;
            for (; i+16 <= 3*width; i+=16)
                vst1q_u8(out+i, veorq_u8(vld1q_u8(row+i), sign));
            for (; i < 3*width; ++i) out[i] = row[i] ^ 128;
            continue;
        }
        if (factor == 2) {
            // This board's OpenCV rounds the vertical average and then the horizontal
            // average. A single rounded sum of four pixels changes many output bytes.
            const uint8_t* next = row + src_step;
            for (; x+8 <= width; x+=8) {
                const auto a = vld3q_u8(row+6*x);
                const auto b = vld3q_u8(next+6*x);
                uint8x8x3_t packed;
                for (int c=0; c<3; ++c) {
                    auto vertical = vrhaddq_u8(a.val[c], b.val[c]);
                    packed.val[c] = veor_u8(vrshrn_n_u16(vpaddlq_u8(vertical),1),sign8);
                }
                vst3_u8(out+3*x,packed);
            }
            for (; x<width; ++x) for (int c=0; c<3; ++c) {
                int i = 6*x+c;
                int left = (row[i]+next[i]+1)>>1;
                int right = (row[i+3]+next[i+3]+1)>>1;
                out[3*x+c] = ((left+right+1)>>1) ^ 128;
            }
        } else {
            // INTER_LINEAR at an exact 3:1 reduction lands on the middle source pixel.
            for (; x+16 <= width; x+=16) {
                const auto a = vld3q_u8(row+9*x);
                const auto b = vld3q_u8(row+9*x+48);
                const auto d = vld3q_u8(row+9*x+96);
                uint8x16x3_t packed;
                for (int c=0; c<3; ++c) {
                    uint8x16x3_t table = {{a.val[c],b.val[c],d.val[c]}};
                    packed.val[c] = veorq_u8(vqtbl3q_u8(table,indices),sign);
                }
                vst3q_u8(out+3*x,packed);
            }
            for (; x<width; ++x)
                for (int c=0; c<3; ++c) out[3*x+c] = row[9*x+3+c] ^ 128;
        }
    }
}
