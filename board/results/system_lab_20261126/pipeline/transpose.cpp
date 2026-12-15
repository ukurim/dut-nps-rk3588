#include <arm_neon.h>
#include <cstdint>

// One 8x8 block contains eight adjacent pixels from each of eight planes.
static inline void write_block(const uint8_t* src, uint8_t* dst, int plane) {
    uint8x8x2_t pairs[4];
    for (int i = 0; i < 4; ++i)
        pairs[i] = vtrn_u8(vld1_u8(src + (2*i)*plane), vld1_u8(src + (2*i+1)*plane));
    for (int i = 0; i < 2; ++i) {
        auto a = vtrn_u16(vreinterpret_u16_u8(pairs[0].val[i]), vreinterpret_u16_u8(pairs[1].val[i]));
        auto b = vtrn_u16(vreinterpret_u16_u8(pairs[2].val[i]), vreinterpret_u16_u8(pairs[3].val[i]));
        for (int j = 0; j < 2; ++j) {
            auto c = vtrn_u32(vreinterpret_u32_u16(a.val[j]), vreinterpret_u32_u16(b.val[j]));
            int pixel = i + 2*j;
            vst1_u8(dst + 24*pixel, vreinterpret_u8_u32(c.val[0]));
            vst1_u8(dst + 24*(pixel+4), vreinterpret_u8_u32(c.val[1]));
        }
    }
}
extern "C" void pack_p2_640(const uint8_t* src, uint8_t* dst) {
    constexpr int plane = 160 * 160;
    for (int pixel = 0; pixel < plane; pixel += 8)
        for (int ch = 0; ch < 24; ch += 8)
            write_block(src + ch*plane + pixel, dst + pixel*24 + ch, plane);
}
