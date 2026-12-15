#include "identity.hpp"
#include "geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cppmot {
namespace {

using Matrix = std::array<double, 9>;
using Box = std::array<double, 4>;
using Point = std::array<double, 2>;

Matrix multiply(const Matrix &a, const Matrix &b) {
    Matrix result{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result[row * 3 + column] =
                a[row * 3] * b[column] + a[row * 3 + 1] * b[3 + column] + a[row * 3 + 2] * b[6 + column];
        }
    }
    return result;
}

Point transported_center(const Box &box, const Matrix &matrix) {
    const Point corners[4] = {{box[0], box[1]}, {box[2], box[1]}, {box[2], box[3]}, {box[0], box[3]}};
    double xmin = std::numeric_limits<double>::infinity();
    double ymin = xmin;
    double xmax = -xmin;
    double ymax = -xmin;
    for (const auto &point : corners) {
        const double x = point[0] * matrix[0] + point[1] * matrix[1] + matrix[2];
        const double y = point[0] * matrix[3] + point[1] * matrix[4] + matrix[5];
        xmin = std::min(xmin, x);
        xmax = std::max(xmax, x);
        ymin = std::min(ymin, y);
        ymax = std::max(ymax, y);
    }
    return {(xmin + xmax) / 2., (ymin + ymax) / 2.};
}

} // namespace

OnlineIdentity::OnlineIdentity(double cutoff) : cutoff_(cutoff) {
    if (!std::isfinite(cutoff) || cutoff < 0.) {
        throw std::invalid_argument("Identity cutoff must be finite and nonnegative");
    }
}

int OnlineIdentity::root(int raw) const {
    const auto alias = active_.find(raw);
    return alias == active_.end() ? raw : alias->second.canonical_id;
}

std::map<int, std::vector<OnlineIdentity::Candidate>>
OnlineIdentity::anchors(int frame, const Matrix &link, const std::map<int, Observation> &current,
                        const std::set<int> &first) const {
    std::map<int, std::vector<Candidate>> result;
    if (first.empty()) {
        return result;
    }
    std::vector<int> peers;
    int earliest = frame;
    for (const int old : seen_) {
        const auto h = history_.find(old);
        if (current.count(old) || h == history_.end() || h->second.size() != 2) {
            continue;
        }
        const auto &history = h->second;
        const int gap = frame - history.back().frame;
        if (gap >= 1 && gap <= 30) {
            peers.push_back(old);
            earliest = std::min(earliest, history.front().frame);
        }
    }
    // Element past is the affine link from past to past+1. Preserve the
    // Python backward composition order, including the older observation.
    std::vector<Matrix> transforms(frame + 1);
    transforms[frame] = identity_matrix();
    for (int past = frame - 1; past >= earliest; --past) {
        const Matrix &arrived = past == frame - 1 ? link : links_.at(past);
        transforms[past] = multiply(transforms[past + 1], arrived);
    }
    struct Prediction {
        int raw;
        int last_frame;
        Point center;
    };
    std::vector<Prediction> predictions;
    for (const int old : peers) {
        const auto &history = history_.at(old);
        const Observation &earlier = history.front();
        const Observation &later = history.back();
        const Point old_center = transported_center(earlier.box, transforms[earlier.frame]);
        const Point last_center = transported_center(later.box, transforms[later.frame]);
        const double gap = frame - later.frame;
        const double elapsed = later.frame - earlier.frame;
        predictions.push_back({old,
                               later.frame,
                               {last_center[0] + (last_center[0] - old_center[0]) * gap / elapsed,
                                last_center[1] + (last_center[1] - old_center[1]) * gap / elapsed}});
    }
    for (const int raw : first) {
        const auto &now = current.at(raw);
        const Box &box = now.box;
        const double area_scale = std::sqrt((box[2] - box[0]) * (box[3] - box[1]));
        if (!(area_scale > 0.) || !std::isfinite(area_scale)) {
            throw std::invalid_argument("New observed box must have positive finite area");
        }
        const auto old = history_.find(raw);
        const bool tentative =
            old != history_.end() && !old->second.empty() && old->second.back().frame == frame - 1;
        const Point center{(box[0] + box[2]) / 2., (box[1] + box[3]) / 2.};
        auto &candidates = result[raw];
        for (const auto &peer : predictions) {
            if (tentative && peer.last_frame == frame - 1) {
                continue;
            }
            const double dx = peer.center[0] - center[0];
            const double dy = peer.center[1] - center[1];
            const double error = std::sqrt(dx * dx + dy * dy) / area_scale;
            if (std::isfinite(error)) {
                candidates.push_back({peer.raw, error});
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
            return a.error < b.error || (a.error == b.error && a.old_id < b.old_id);
        });
    }
    return result;
}

void OnlineIdentity::assign_gallery(const std::map<int, Choices> &edges, int frame) {
    if (edges.empty()) {
        return;
    }
    std::vector<int> requests;
    std::set<int> unique_roots;
    for (const auto &edge : edges) {
        requests.push_back(edge.first);
        for (const auto &choice : edge.second) {
            unique_roots.insert(choice.first);
        }
    }
    if (unique_roots.empty()) {
        return;
    }
    const std::vector<int> roots(unique_roots.begin(), unique_roots.end());
    std::map<int, int> root_index;
    for (int index = 0; index < static_cast<int>(roots.size()); ++index) {
        root_index[roots[index]] = index;
    }
    const int rows = static_cast<int>(requests.size());
    const int columns = static_cast<int>(roots.size()) + rows;
    const double reward = std::min(rows, static_cast<int>(roots.size())) + 1.;
    const double scale = cutoff_ == 0. ? 1. : cutoff_;
    std::vector<double> costs(rows * columns, 0.);
    for (int row = 0; row < rows; ++row) {
        std::fill(costs.begin() + row * columns, costs.begin() + row * columns + roots.size(), 1.);
        for (const auto &choice : edges.at(requests[row])) {
            costs[row * columns + root_index.at(choice.first)] = choice.second.error / scale - reward;
        }
    }
    for (const auto &[row, column] : rectangular_assignment(costs, rows, columns)) {
        if (column >= static_cast<int>(roots.size()) || costs[row * columns + column] >= 0.) {
            continue;
        }
        const int request = requests[row];
        const int canonical = roots[column];
        const Candidate &selected = edges.at(request).at(canonical);
        active_[request] = {selected.old_id, canonical, frame};
    }
}

std::vector<int> OnlineIdentity::step(int frame, const Matrix &link,
                                      const std::vector<IdentityObservation> &actual_observations,
                                      const std::vector<int> &published_raw_ids) {
    if (frame != frame_ + 1) {
        throw std::invalid_argument("Identity frames must arrive once and in order");
    }
    if (!std::all_of(link.begin(), link.end(), [](double x) { return std::isfinite(x); }) ||
        link[6] != 0. || link[7] != 0. || link[8] != 1.) {
        throw std::invalid_argument("Identity link must be a finite affine 3x3 matrix");
    }
    std::map<int, Observation> current;
    std::set<std::int64_t> used_rows;
    for (const auto &actual : actual_observations) {
        if (!std::all_of(actual.box.begin(), actual.box.end(),
                         [](double x) { return std::isfinite(x); }) ||
            !used_rows.insert(actual.row).second ||
            !current.emplace(actual.raw_id, Observation{frame, actual.row, actual.box}).second) {
            throw std::invalid_argument("Actual observations need unique raw IDs and detector rows");
        }
    }
    std::set<int> published;
    std::set<int> first;
    std::set<int> preexisting;
    for (const int raw : published_raw_ids) {
        if (!current.count(raw) || !published.insert(raw).second) {
            throw std::invalid_argument("Published raw IDs must bind unique current observations");
        }
        (seen_.count(raw) ? preexisting : first).insert(raw);
    }
    event_count_ = static_cast<int>(first.size());
    const auto candidates = anchors(frame, link, current, first);
    std::set<int> live_roots;
    for (const auto &alias : active_) {
        live_roots.insert(alias.second.canonical_id);
    }
    std::map<int, std::vector<int>> claims_by_root;
    for (const int raw : preexisting) {
        claims_by_root[root(raw)].push_back(raw);
    }
    for (const auto &entry : claims_by_root) {
        const int canonical = entry.first;
        const auto &claims = entry.second;
        if (claims.size() < 2) {
            continue;
        }
        int winner = claims.front();
        if (std::find(claims.begin(), claims.end(), canonical) != claims.end()) {
            winner = canonical;
        } else {
            const auto previous = last_publisher_.find(canonical);
            if (previous != last_publisher_.end() &&
                std::find(claims.begin(), claims.end(), previous->second) != claims.end()) {
                winner = previous->second;
            } else {
                for (const int raw : claims) {
                    if (last_publication_.at(raw) > last_publication_.at(winner) ||
                        (last_publication_.at(raw) == last_publication_.at(winner) && raw < winner)) {
                        winner = raw;
                    }
                }
            }
        }
        for (const int raw : claims) {
            if (raw != winner) {
                if (active_.erase(raw) != 1)
                    throw std::logic_error("A colliding noncanonical owner must be an active alias");
                ++event_count_;
            }
        }
    }
    std::map<int, int> occupied;
    for (const int raw : preexisting) {
        if (!occupied.emplace(root(raw), raw).second) {
            throw std::logic_error("Existing canonical collisions must be resolved");
        }
    }
    std::map<int, Choices> edges;
    for (const auto &anchor : candidates) {
        const int raw = anchor.first;
        const auto &ordered = anchor.second;
        if (live_roots.count(raw) || ordered.empty()) {
            continue;
        }
        if (active_.count(raw)) {
            throw std::logic_error("Accepted identity source cannot have a first publication again");
        }
        if (ordered.front().error > cutoff_) {
            continue;
        }
        Choices choices;
        for (const auto &peer : ordered) {
            const int canonical = root(peer.old_id);
            if (!seen_.count(canonical) || active_.count(canonical)) {
                throw std::logic_error("Canonical root must be an unmapped previous raw ID");
            }
            if (peer.error <= cutoff_ && !occupied.count(canonical)) {
                choices.emplace(canonical, peer);
            }
        }
        if (!choices.empty()) {
            edges.emplace(raw, std::move(choices));
        }
    }
    assign_gallery(edges, frame);
    for (const auto &alias : active_) {
        if (active_.count(alias.second.canonical_id)) {
            throw std::logic_error("Canonical aliases must remain flat");
        }
    }
    std::vector<int> output;
    std::map<int, int> emitted;
    output.reserve(published_raw_ids.size());
    for (const int raw : published_raw_ids) {
        const int canonical = root(raw);
        if (!emitted.emplace(canonical, raw).second) {
            throw std::logic_error("A native frame must have unique emitted IDs");
        }
        output.push_back(canonical);
    }
    for (const auto &item : current) {
        auto &history = history_[item.first];
        history.push_back(item.second);
        if (history.size() > 2) {
            history.pop_front();
        }
    }
    links_.push_back(link);
    frame_ = frame;
    seen_.insert(published.begin(), published.end());
    for (const int raw : published) {
        last_publication_[raw] = frame;
    }
    for (const auto &item : emitted) {
        last_publisher_[item.first] = item.second;
    }
    return output;
}

} // namespace cppmot
