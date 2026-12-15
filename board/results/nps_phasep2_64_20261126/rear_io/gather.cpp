#include <cmath>
#include <cstdint>

// The existing decoder reads regression channels only after this class gate.
extern "C" void gather_p2(const __fp16* blocked_reg, const __fp16* blocked_cls,
                          __fp16* reg, __fp16* cls, int cells) {
    constexpr float cutoff = .005f;
    const float min_logit = std::log(cutoff / (1.f - cutoff));
    constexpr int lanes = 8;
    for (int i = 0; i < cells; ++i) {
        cls[i] = blocked_cls[i * lanes];
        if (static_cast<float>(cls[i]) < min_logit) continue;
        for (int block = 0; block < 8; ++block) {
            const __fp16* tile = blocked_reg + (block * cells + i) * lanes;
            for (int lane = 0; lane < lanes; ++lane) {
                reg[(block * lanes + lane) * cells + i] = tile[lane];
            }
        }
    }
}
