// Board smoke test and association-only timing, using real dev12 inputs.
#include "mot640.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

template <typename T> void read_items(std::ifstream &f, T *data, size_t n) {
    if (n && !f.read(reinterpret_cast<char *>(data), n * sizeof(T)))
        throw std::runtime_error("invalid/truncated fixture");
}
void check(const char *path) {
    std::ifstream input(path, std::ios::binary);
    char magic[8];
    read_items(input, magic, 8);
    if (std::memcmp(magic, "MOT640F1", 8))
        throw std::runtime_error("wrong fixture header");
    uint32_t frames;
    read_items(input, &frames, 1);
    if (!frames)
        throw std::runtime_error("empty video");
    std::unique_ptr<void, decltype(&mot640_destroy)> ctx(mot640_create(), mot640_destroy);
    if (!ctx)
        throw std::runtime_error(mot640_error());
    std::vector<double> times;
    size_t records = 0;
    int coarse_differences = 0;
    for (uint32_t t = 1; t <= frames; ++t) {
        uint32_t h[3];
        read_items(input, h, 3);
        if (h[1] > h[0] || h[0] > 300)
            throw std::runtime_error("invalid frame counts");
        double lk[9], cpd[9];
        read_items(input, lk, 9);
        read_items(input, cpd, 9);
        std::vector<float> det(6 * h[0]);
        read_items(input, det.data(), det.size());
        std::vector<Mot640Row> expected(h[1]), out(h[0]);
        static_assert(sizeof(Mot640Row) == 48, "unexpected ABI");
        read_items(input, expected.data(), expected.size());
        Mot640Info info{};
        const auto start = std::chrono::steady_clock::now();
        int n = mot640_step(ctx.get(), det.data(), h[0], lk, out.data(), h[0], &info);
        times.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        if (n < 0)
            throw std::runtime_error(mot640_error());
        if (n != int(h[1]) || info.cpd_accepted != int(h[2]))
            throw std::runtime_error("count or CPD gate mismatch at frame " + std::to_string(t));
        for (int j = 0; j < 9; ++j)
            if (std::abs(info.cpd_matrix[j] - cpd[j]) > 1.e-4)
                throw std::runtime_error("CPD matrix mismatch at frame " + std::to_string(t));
        for (int j = 0; j < n; ++j) {
            const auto &a = out[j];
            const auto &b = expected[j];
            if (a.row != b.row || a.id != b.id || a.raw_id != b.raw_id || a.score != b.score)
                throw std::runtime_error("ID/row/score mismatch at frame " + std::to_string(t));
            if (!std::equal(a.xywh, a.xywh + 4, b.xywh))
                ++coarse_differences;
        }
        records += n;
    }
    if (input.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("extra fixture bytes");
    if (coarse_differences)
        throw std::runtime_error("coarse coordinates differ for " + std::to_string(coarse_differences) +
                                 " rows");
    const double mean = std::accumulate(times.begin(), times.end(), 0.) / times.size();
    std::sort(times.begin(), times.end());
    double pos = .95 * (times.size() - 1);
    size_t l = size_t(pos);
    double p95 = times[l] + (pos - l) * (times[std::min(l + 1, times.size() - 1)] - times[l]);
    std::cout << path << ',' << frames << ',' << records << ',' << coarse_differences << ','
              << std::fixed << std::setprecision(4) << mean << ',' << p95 << '\n';
}
int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "usage: check640 fixtures/*.bin\n";
        return 2;
    }
    std::cout
        << "fixture,frames,matched_rows,coarse_xywh_differences,association_avg_ms,association_p95_ms\n";
    for (int i = 1; i < argc; ++i)
        try {
            check(argv[i]);
        } catch (const std::exception &e) {
            std::cerr << argv[i] << ": " << e.what() << '\n';
            return 1;
        }
}
