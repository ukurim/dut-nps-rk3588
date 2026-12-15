#include "mot640.h"
#include "geometry.hpp"
#include "identity.hpp"
#include "tracker.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace {
using namespace cppmot;
using Clock = std::chrono::steady_clock;
thread_local std::string last_error;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double mot_decimal(double value) {
    // Extend before multiplying: a binary64 product can round to a half
    // integer even though the exact value is just below or above the tie.
    return double(std::nearbyintl(static_cast<long double>(value) * 1000.L) / 1000.L);
}

Point extent(const Box &b) { return {b[2] - b[0], b[3] - b[1]}; }

struct RiskScoring {
    std::map<int, double> variances;
    int changed[2]{};

    void prepare(int frame, const std::vector<TrackView> &tracks, const std::vector<Detection> &high) {
        variances.clear();
        changed[0] = changed[1] = 0;
        std::vector<TrackView> eligible;
        for (const auto &t : tracks) {
            if (t.state == 1 && t.activated && t.frame == frame - 1 && t.box[2] > t.box[0] &&
                t.box[3] > t.box[1])
                eligible.push_back(t);
        }
        if (eligible.size() < 4 || high.size() < 4)
            return;
        auto donors = eligible;
        auto current = high;
        std::sort(donors.begin(), donors.end(), [](const auto &a, const auto &b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        });
        std::sort(current.begin(), current.end(), [](const auto &a, const auto &b) {
            return a.score != b.score ? a.score > b.score : a.row < b.row;
        });
        if (donors.size() > 32)
            donors.resize(32);
        if (current.size() > 32)
            current.resize(32);
        std::vector<Point> x, y, scales;
        for (const auto &det : current)
            y.push_back(box_center(det.box));
        for (const auto &t : donors) {
            x.push_back(box_center(t.box));
            auto a = extent(t.box);
            for (const auto &det : current) {
                auto b = extent(det.box);
                scales.push_back({(std::max(a[0], 1.) + std::max(b[0], 1.)) * .5,
                                  (std::max(a[1], 1.) + std::max(b[1], 1.)) * .5});
            }
        }
        // Frozen 640 deployment uses the same unit appearance vector on every
        // eligible row. Its pairwise cosine is exactly one.
        auto support =
            constellation_match(x, y, scales, std::vector<double>(scales.size(), 1.), identity_matrix());
        for (const auto &t : eligible) {
            std::vector<Point> other_x, other_y;
            for (const auto &ij : support.pairs) {
                if (donors[ij.first].id != t.id) {
                    other_x.push_back(x[ij.first]);
                    other_y.push_back(y[ij.second]);
                }
            }
            auto field = residual_field(other_x, other_y, box_center(t.box), extent(t.box));
            if (field.available)
                variances[t.id] = field.variance;
        }
    }

    void modify(int stage, const std::vector<TrackView> &tracks,
                const std::vector<Detection> &detections, std::vector<float> &costs) {
        if (variances.empty() || detections.empty())
            return;
        std::vector<Box> boxes;
        for (const auto &d : detections)
            boxes.push_back(d.box);
        std::vector<float> original(boxes.size());
        for (size_t i = 0; i < tracks.size(); ++i) {
            auto field = variances.find(tracks[i].id);
            if (field == variances.end())
                continue;
            size_t start = i * boxes.size();
            for (size_t j = 0; j < boxes.size(); ++j)
                original[j] = 1.f - costs[start + j];
            auto scores = profile_overlap(tracks[i].box, boxes, field->second, original);
            for (size_t j = 0; j < boxes.size(); ++j) {
                if (scores[j] > original[j]) {
                    float value = 1.f - scores[j];
                    changed[stage] += value != costs[start + j];
                    costs[start + j] = value;
                }
            }
        }
    }
};

struct Context {
    Tracker tracker;
    OnlineIdentity identity;
    RiskScoring risk;
    std::vector<Box> previous;
    int next_row = 0;
    bool failed = false;
    std::string cpd_reason;

    Context() {
        tracker.set_hooks(
            [this](int f, const auto &tracks, const auto &high) { risk.prepare(f, tracks, high); },
            [this](int s, const auto &tracks, const auto &detections, auto &costs) {
                risk.modify(s, tracks, detections, costs);
            });
    }
    int step(const float *input, int count, const Matrix3 &lk, Mot640Row *output, Mot640Info &info) {
        const auto start = Clock::now();
        std::vector<Detection> detections;
        std::vector<int> candidates;
        for (int i = 0; i < count; ++i) {
            const float *row = input + 6 * i;
            if (!std::all_of(row, row + 6, [](float v) { return std::isfinite(v); }) ||
                row[2] <= row[0] || row[3] <= row[1] || row[5] != 0.f)
                throw std::invalid_argument("invalid 640 single-class detector row");
            detections.push_back({{row[0], row[1], row[2], row[3]}, row[4], next_row + i, 0});
            if (row[4] > .35f)
                candidates.push_back(i);
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [&](int a, int b) { return detections[a].score > detections[b].score; });
        if (candidates.size() > 32)
            candidates.resize(32);
        std::vector<Box> current;
        for (int i : candidates)
            current.push_back(detections[i].box);
        auto cpd = estimate_cpd(previous, current, lk);
        cpd_reason = cpd.reason;
        previous = std::move(current);
        const auto before_bot = Clock::now();
        auto frame = tracker.update(detections, cpd.matrix);
        const auto before_identity = Clock::now();
        std::vector<IdentityObservation> actual;
        for (auto [id, row] : frame.observed)
            actual.push_back({id, row, detections.at(row - next_row).box});
        std::vector<int> ids;
        for (const auto &t : frame.published)
            ids.push_back(t.id);
        auto canonical = identity.step(frame.frame, cpd.matrix, actual, ids);
        if (canonical.size() != frame.published.size() || canonical.size() > detections.size())
            throw std::logic_error("invalid publication population");
        for (size_t k = 0; k < canonical.size(); ++k) {
            const auto &p = frame.published[k];
            auto &o = output[k];
            o.row = p.row - next_row;
            o.raw_id = p.id;
            o.id = canonical[k];
            o.score = p.score;
            const auto center = box_center(detections.at(o.row).box);
            // Python hybrid publication rounds KF width/height to 3 decimals
            // before re-centering it on the original detection.
            for (int axis = 0; axis < 2; ++axis) {
                double size = mot_decimal(double(p.box[axis + 2] - p.box[axis]));
                o.xywh[axis + 2] = size;
                o.xywh[axis] = mot_decimal(center[axis] - size / 2.);
            }
        }
        next_row += count;
        std::copy(cpd.matrix.begin(), cpd.matrix.end(), info.cpd_matrix);
        info.cpd_accepted = cpd.accepted;
        info.fields = int(risk.variances.size());
        info.changed_high = risk.changed[0];
        info.changed_low = risk.changed[1];
        info.cpd_ms = elapsed_ms(start, before_bot);
        info.bot_ms = elapsed_ms(before_bot, before_identity);
        info.identity_ms = elapsed_ms(before_identity, Clock::now());
        return int(canonical.size());
    }
};
} // namespace

extern "C" void *mot640_create() {
    try {
        return new Context;
    } catch (const std::exception &err) {
        last_error = err.what();
        return nullptr;
    }
}
extern "C" void mot640_destroy(void *ptr) { delete static_cast<Context *>(ptr); }
extern "C" const char *mot640_error() { return last_error.c_str(); }
extern "C" const char *mot640_details(void *ptr, int *events) {
    auto &ctx = *static_cast<Context *>(ptr);
    *events = ctx.identity.event_count();
    return ctx.cpd_reason.c_str();
}
extern "C" int mot640_skip(void *ptr, int count) {
    auto *ctx = static_cast<Context *>(ptr);
    try {
        if (!ctx || ctx->failed || count < 0)
            throw std::invalid_argument("invalid context or skipped frame count");
        for (int i = 0; i < count; ++i) {
            const int frame = ctx->tracker.skip();
            ctx->identity.step(frame, cppmot::identity_matrix(), {}, {});
        }
        return 0;
    } catch (const std::exception &err) {
        if (ctx)
            ctx->failed = true;
        last_error = err.what();
        return -1;
    }
}
extern "C" int mot640_step(void *ptr, const float *detections, int count, const double *matrix,
                           Mot640Row *output, int capacity, Mot640Info *info) {
    auto *ctx = static_cast<Context *>(ptr);
    try {
        if (!ctx || ctx->failed || count < 0 || count > 300 || capacity < count || !matrix || !info ||
            (count && (!detections || !output)))
            throw std::invalid_argument("invalid context, capacity, or inputs");
        Matrix3 lk;
        std::copy(matrix, matrix + 9, lk.begin());
        if (!std::all_of(lk.begin(), lk.end(), [](double v) { return std::isfinite(v); }) ||
            lk[6] != 0. || lk[7] != 0. || lk[8] != 1.)
            throw std::invalid_argument("expected original 3x3 LK affine");
        return ctx->step(detections, count, lk, output, *info);
    } catch (const std::exception &err) {
        if (ctx)
            ctx->failed = true;
        last_error = err.what();
        return -1;
    }
}
