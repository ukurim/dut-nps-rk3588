#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <vector>

namespace cppmot {

struct IdentityObservation {
    int raw_id;
    std::int64_t row;
    std::array<double, 4> box;
};

// Causal first-publication / gallery identity recovery used by the frozen tracker.
class OnlineIdentity {
  public:
    explicit OnlineIdentity(double cutoff = 2.998511778853008);
    int event_count() const { return event_count_; }

    // The returned canonical IDs follow published_raw_ids in its original order.
    // actual_observations includes actual assignments that were not published.
    std::vector<int> step(int frame, const std::array<double, 9> &previous_to_current,
                          const std::vector<IdentityObservation> &actual_observations,
                          const std::vector<int> &published_raw_ids);

  private:
    struct Observation {
        int frame;
        std::int64_t row;
        std::array<double, 4> box;
    };
    struct Alias {
        int old_id;
        int canonical_id;
        int accepted_at;
    };
    struct Candidate {
        int old_id;
        double error;
    };

    using Matrix = std::array<double, 9>;
    using Choices = std::map<int, Candidate>;

    int root(int raw) const;
    std::map<int, std::vector<Candidate>> anchors(int frame, const Matrix &link,
                                                  const std::map<int, Observation> &current,
                                                  const std::set<int> &first) const;
    void assign_gallery(const std::map<int, Choices> &edges, int frame);

    double cutoff_;
    int frame_ = 0;
    int event_count_ = 0;
    std::vector<Matrix> links_;
    std::map<int, std::deque<Observation>> history_;
    std::set<int> seen_;
    std::map<int, Alias> active_;
    std::map<int, int> last_publication_;
    std::map<int, int> last_publisher_;
};

} // namespace cppmot
