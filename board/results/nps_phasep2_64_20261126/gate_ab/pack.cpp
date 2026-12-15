#include <cstddef>
#include <cstdint>

// Operate on FP16 bit patterns so every packed entry matches the existing lookup table.
extern "C" void pack_with_presence(const uint8_t* src, uint16_t* dst, const uint16_t* lut,
                                   size_t size, uint16_t* present) {
    unsigned combined = 0;
    for (size_t i = 0; i < size; ++i) {
        const auto value = src[i];
        dst[i] = lut[value];
        combined |= value;
    }
    *present = combined ? 0x3c00 : 0; // IEEE binary16 1.0 or 0.0
}
