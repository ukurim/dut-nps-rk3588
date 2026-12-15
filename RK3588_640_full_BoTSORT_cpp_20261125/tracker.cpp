// Port of the bound Ultralytics 8.4.63 no-ReID, LowScoreFixed BoT lifecycle.
#include "tracker.hpp"
#include "lap.hpp"
#include "geometry.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace cppmot {
namespace {
using Mean = Eigen::Matrix<double, 8, 1>;
using Cov = Eigen::Matrix<double, 8, 8>;
using Ptr = std::shared_ptr<struct Track>;

enum State { New = 0, Tracked = 1, Lost = 2, Removed = 3 };

struct Track {
    Mean mean = Mean::Zero();
    Cov cov = Cov::Zero();
    int id = 0, row = -1, frame = 0, start = 0, state = New, cls = 0;
    bool activated = false;
    bool initial_float32 = false;
    float score = 0;
    Box box() const {
        if (initial_float32) {
            float w = mean[2], h = mean[3];
            float left = float(mean[0]) - w / 2.f, top = float(mean[1]) - h / 2.f;
            return {left, top, float(left + w), float(top + h)};
        }
        double left = mean[0] - mean[2] / 2, top = mean[1] - mean[3] / 2;
        return {left, top, left + mean[2], top + mean[3]};
    }
    TrackView view() const { return {box(), id, row, frame, start, state, activated, score}; }
};

struct Measured {
    Detection det;
    std::array<float, 4> xywh;
};

Measured measured(const Detection &input) {
    float x1 = input.box[0], y1 = input.box[1], x2 = input.box[2], y2 = input.box[3];
    float w = x2 - x1, h = y2 - y1;
    float cx = (x1 + x2) / 2.f, cy = (y1 + y2) / 2.f;
    float left = cx - w / 2.f, top = cy - h / 2.f;
    Measured out{input, {left + w / 2.f, top + h / 2.f, w, h}};
    out.det.box = {left, top, float(left + w), float(top + h)};
    return out;
}

void predict(Track &t) {
    t.initial_float32 = false;
    if (t.state != Tracked) {
        t.mean[6] = 0;
        t.mean[7] = 0;
    }
    double wh[4] = {t.mean[2], t.mean[3], t.mean[2], t.mean[3]};
    Cov transition = Cov::Identity();
    for (int i = 0; i < 4; ++i)
        transition(i, i + 4) = 1.;
    t.mean = (transition * t.mean).eval();
    t.cov = (transition * t.cov * transition.transpose()).eval();
    for (int i = 0; i < 4; ++i) {
        t.cov(i, i) += std::pow(wh[i] / 20., 2);
        t.cov(i + 4, i + 4) += std::pow(wh[i] / 160., 2);
    }
}

void warp(Track &t, const Matrix3 &h) {
    t.initial_float32 = false;
    Cov r = Cov::Zero();
    for (int p = 0; p < 4; ++p) {
        r(2 * p, 2 * p) = h[0];
        r(2 * p, 2 * p + 1) = h[1];
        r(2 * p + 1, 2 * p) = h[3];
        r(2 * p + 1, 2 * p + 1) = h[4];
    }
    t.mean = (r * t.mean).eval();
    t.mean[0] += h[2];
    t.mean[1] += h[5];
    t.cov = (r * t.cov * r.transpose()).eval();
}

void initiate(Track &t, const Measured &m, int frame, int id) {
    for (int i = 0; i < 4; ++i)
        t.mean[i] = m.xywh[i];
    t.mean.tail<4>().setZero();
    t.cov.setZero();
    for (int i = 0; i < 4; ++i) {
        double extent = m.xywh[i % 2 + 2];
        t.cov(i, i) = std::pow(extent / 10., 2);
        t.cov(i + 4, i + 4) = std::pow(extent / 16., 2);
    }
    t.id = id;
    t.frame = t.start = frame;
    t.state = Tracked;
    t.activated = frame == 1;
    t.initial_float32 = true;
    t.row = m.det.row;
    t.score = m.det.score;
    t.cls = m.det.cls;
}

void update_track(Track &t, const Measured &m, int frame) {
    t.initial_float32 = false;
    Eigen::Matrix4d projected = t.cov.topLeftCorner<4, 4>();
    for (int i = 0; i < 4; ++i)
        projected(i, i) += std::pow(t.mean[i % 2 + 2] / 20., 2);
    // NumPy solve uses general LU, including covariance roundoff asymmetry.
    Eigen::Matrix<double, 8, 4> gain =
        projected.partialPivLu().solve(t.cov.leftCols<4>().transpose()).transpose();
    Eigen::Vector4d innovation;
    for (int i = 0; i < 4; ++i)
        innovation[i] = m.xywh[i] - t.mean[i];
    t.mean += (gain * innovation).eval();
    t.cov -= (gain * projected * gain.transpose()).eval();
    t.frame = frame;
    t.state = Tracked;
    t.activated = true;
    t.row = m.det.row;
    t.score = m.det.score;
    t.cls = m.det.cls;
}

float iou_cost(const Box &a, const Box &b) {
    // The original matching helper casts all coordinates to float32 first.
    float ax1 = a[0], ay1 = a[1], ax2 = a[2], ay2 = a[3];
    float bx1 = b[0], by1 = b[1], bx2 = b[2], by2 = b[3];
    float intersection = std::max(0.f, std::min(ax2, bx2) - std::max(ax1, bx1)) *
                         std::max(0.f, std::min(ay2, by2) - std::max(ay1, by1));
    float area = (bx2 - bx1) * (by2 - by1) + (ax2 - ax1) * (ay2 - ay1) - intersection;
    return 1.f - intersection / (area + 1e-7f);
}

std::vector<Ptr> joint(std::vector<Ptr> a, const std::vector<Ptr> &b) {
    std::unordered_set<int> ids;
    for (const auto &t : a)
        ids.insert(t->id);
    for (const auto &t : b)
        if (!ids.count(t->id))
            a.push_back(t);
    return a;
}

std::vector<Ptr> subtract(const std::vector<Ptr> &a, const std::vector<Ptr> &b) {
    std::unordered_set<int> ids;
    for (const auto &t : b)
        ids.insert(t->id);
    std::vector<Ptr> out;
    for (const auto &t : a)
        if (!ids.count(t->id))
            out.push_back(t);
    return out;
}

std::vector<TrackView> views(const std::vector<Ptr> &tracks) {
    std::vector<TrackView> out;
    for (const auto &t : tracks)
        out.push_back(t->view());
    return out;
}

std::vector<Detection> detections(const std::vector<Measured> &values) {
    std::vector<Detection> out;
    for (const auto &m : values)
        out.push_back(m.det);
    return out;
}
} // namespace

struct Tracker::Impl {
    TrackerConfig config;
    int frame = 0, next_id = 1;
    std::vector<Ptr> tracked, lost, removed;
    BeforeFirst before_first;
    ModifyCost modify_cost;

    explicit Impl(TrackerConfig c) : config(c) {}

    Assignment assign(const std::vector<Ptr> &pool, const std::vector<Measured> &det, double threshold,
                      int stage, bool fuse) {
        int n = pool.size(), m = det.size();
        std::vector<float> costs(n * m);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j)
                costs[i * m + j] = iou_cost(pool[i]->box(), det[j].det.box);
        if (stage >= 0 && n && m && modify_cost)
            modify_cost(stage, views(pool), detections(det), costs);
        if (fuse)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < m; ++j)
                    costs[i * m + j] = 1.f - (1.f - costs[i * m + j]) * det[j].det.score;
        return linear_assignment(std::vector<double>(costs.begin(), costs.end()), n, m, threshold);
    }

    void apply(const Assignment &assignment, const std::vector<Ptr> &pool,
               const std::vector<Measured> &det, std::vector<Ptr> &activated, std::vector<Ptr> &refind) {
        for (auto [i, j] : assignment.matches) {
            bool was_tracked = pool[i]->state == Tracked;
            update_track(*pool[i], det[j], frame);
            (was_tracked ? activated : refind).push_back(pool[i]);
        }
    }

    FrameResult run(const std::vector<Detection> &input, const Matrix3 &h) {
        ++frame;
        std::vector<Measured> high, low;
        for (const auto &d : input) {
            // NumPy compares the score array against float32-cast thresholds.
            if (d.score >= float(config.high_threshold))
                high.push_back(measured(d));
            else if (d.score > float(config.low_threshold))
                low.push_back(measured(d));
        }
        std::vector<Ptr> unconfirmed, confirmed, activated, refind, new_lost, new_removed;
        for (const auto &t : tracked)
            (t->activated ? confirmed : unconfirmed).push_back(t);
        auto pool = joint(confirmed, lost);
        for (auto &t : pool) {
            predict(*t);
            warp(*t, h);
        }
        for (auto &t : unconfirmed)
            warp(*t, h);
        if (before_first)
            before_first(frame, views(pool), detections(high));
        auto first = assign(pool, high, config.match_threshold, 0, config.fuse_score);
        apply(first, pool, high, activated, refind);
        std::vector<Ptr> second_pool;
        for (int i : first.unmatched_rows)
            if (pool[i]->state == Tracked)
                second_pool.push_back(pool[i]);
        auto second = assign(second_pool, low, .5, 1, false);
        apply(second, second_pool, low, activated, refind);
        for (int i : second.unmatched_rows) {
            second_pool[i]->state = Lost;
            new_lost.push_back(second_pool[i]);
        }
        std::vector<Measured> remaining;
        for (int j : first.unmatched_cols)
            remaining.push_back(high[j]);
        auto pending = assign(unconfirmed, remaining, .7, -1, config.fuse_score);
        for (auto [i, j] : pending.matches) {
            update_track(*unconfirmed[i], remaining[j], frame);
            activated.push_back(unconfirmed[i]);
        }
        for (int i : pending.unmatched_rows) {
            unconfirmed[i]->state = Removed;
            new_removed.push_back(unconfirmed[i]);
        }
        for (int j : pending.unmatched_cols) {
            const auto &d = remaining[j];
            // Python checks an individual np.float32 scalar against a Python float.
            if (double(d.det.score) < config.new_threshold)
                continue;
            auto t = std::make_shared<Track>();
            initiate(*t, d, frame, next_id++);
            activated.push_back(t);
        }

        FrameResult out;
        out.frame = frame;
        for (const auto &t : activated)
            out.observed.emplace_back(t->id, t->row);
        for (const auto &t : refind)
            out.observed.emplace_back(t->id, t->row);
        for (const auto &t : lost)
            if (frame - t->frame > config.buffer) {
                t->state = Removed;
                new_removed.push_back(t);
            }
        std::vector<Ptr> still_tracked;
        for (const auto &t : tracked)
            if (t->state == Tracked)
                still_tracked.push_back(t);
        tracked = joint(joint(still_tracked, activated), refind);
        lost = subtract(lost, tracked);
        lost.insert(lost.end(), new_lost.begin(), new_lost.end());
        lost = subtract(lost, removed);
        std::set<int> duplicate_tracked, duplicate_lost;
        for (int i = 0; i < int(tracked.size()); ++i)
            for (int j = 0; j < int(lost.size()); ++j) {
                if (iou_cost(tracked[i]->box(), lost[j]->box()) < .15f) {
                    if (tracked[i]->frame - tracked[i]->start > lost[j]->frame - lost[j]->start)
                        duplicate_lost.insert(j);
                    else
                        duplicate_tracked.insert(i);
                }
            }
        std::vector<Ptr> dedup;
        for (int i = 0; i < int(tracked.size()); ++i)
            if (!duplicate_tracked.count(i))
                dedup.push_back(tracked[i]);
        tracked.swap(dedup);
        dedup.clear();
        for (int i = 0; i < int(lost.size()); ++i)
            if (!duplicate_lost.count(i))
                dedup.push_back(lost[i]);
        lost.swap(dedup);
        removed.insert(removed.end(), new_removed.begin(), new_removed.end());
        if (removed.size() > 1000)
            removed.erase(removed.begin(), removed.end() - 1000);
        for (const auto &t : tracked)
            if (t->activated) {
                auto b = t->box();
                out.published.push_back({t->id,
                                         t->row,
                                         {float(b[0]), float(b[1]), float(b[2]), float(b[3])},
                                         t->score,
                                         t->cls});
            }
        return out;
    }
};

Tracker::Tracker(TrackerConfig config) : impl_(std::make_unique<Impl>(config)) {}
Tracker::~Tracker() = default;
Tracker::Tracker(Tracker &&) noexcept = default;
Tracker &Tracker::operator=(Tracker &&) noexcept = default;
void Tracker::set_hooks(BeforeFirst first, ModifyCost cost) {
    impl_->before_first = std::move(first);
    impl_->modify_cost = std::move(cost);
}
FrameResult Tracker::update(const std::vector<Detection> &d, const Matrix3 &h) {
    return impl_->run(d, h);
}
int Tracker::skip() {
    auto &state = *impl_;
    ++state.frame;
    for (auto *pool : {&state.tracked, &state.lost}) {
        pool->erase(std::remove_if(pool->begin(), pool->end(), [&](const Ptr &track) {
            if (state.frame - track->frame <= state.config.buffer)
                return false;
            track->state = Removed;
            state.removed.push_back(track);
            return true;
        }), pool->end());
    }
    std::vector<Ptr> confirmed;
    const auto identity = identity_matrix();
    for (const auto &track : state.tracked) {
        if (track->activated)
            confirmed.push_back(track);
        else
            warp(*track, identity);
    }
    for (const auto &track : joint(confirmed, state.lost)) {
        predict(*track);
        warp(*track, identity);
    }
    return state.frame;
}
std::vector<TrackView> Tracker::active_views() const { return views(impl_->tracked); }
} // namespace cppmot
