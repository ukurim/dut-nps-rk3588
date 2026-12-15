#pragma once

#include <array>
#include <functional>
#include <memory>
#include <vector>

namespace cppmot {
using Box = std::array<double, 4>;
using Matrix3 = std::array<double, 9>;

struct Detection {
    Box box{};
    float score = 0;
    int row = -1;
    int cls = 0;
};

struct TrackView {
    Box box{};
    int id = 0;
    int row = -1;
    int frame = 0;
    int start = 0;
    int state = 0;
    bool activated = false;
    float score = 0;
};

struct Published {
    int id = 0;
    int row = -1;
    std::array<float, 4> box{};
    float score = 0;
    int cls = 0;
};

struct FrameResult {
    int frame = 0;
    std::vector<Published> published;
    std::vector<std::pair<int, int>> observed;
};

struct TrackerConfig {
    double high_threshold = .4;
    double low_threshold = .1;
    double new_threshold = .7;
    double match_threshold = .8;
    int buffer = 30;
    bool fuse_score = true;
};

class Tracker {
  public:
    using BeforeFirst =
        std::function<void(int, const std::vector<TrackView> &, const std::vector<Detection> &)>;
    using ModifyCost = std::function<void(int, const std::vector<TrackView> &,
                                          const std::vector<Detection> &, std::vector<float> &)>;
    explicit Tracker(TrackerConfig config = {});
    ~Tracker();
    Tracker(Tracker &&) noexcept;
    Tracker &operator=(Tracker &&) noexcept;
    void set_hooks(BeforeFirst before_first, ModifyCost modify_cost);
    FrameResult update(const std::vector<Detection> &detections, const Matrix3 &motion);
    int skip();
    std::vector<TrackView> active_views() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cppmot
