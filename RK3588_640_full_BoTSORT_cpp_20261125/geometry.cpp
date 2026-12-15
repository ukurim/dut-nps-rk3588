#include "geometry.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace cppmot {
namespace {
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Vec2 = Eigen::Vector2d;

Mat points_matrix(const std::vector<Point> &points) {
    Mat value(points.size(), 2);
    for (int i = 0; i < value.rows(); ++i)
        for (int j = 0; j < 2; ++j)
            value(i, j) = points[i][j];
    return value;
}

int numpy_rank(const Mat &value) {
    Eigen::JacobiSVD<Mat> svd(value);
    const auto &singular = svd.singularValues();
    if (!singular.size())
        return 0;
    double tolerance =
        singular[0] * std::max(value.rows(), value.cols()) * std::numeric_limits<double>::epsilon();
    int rank = 0;
    for (int i = 0; i < singular.size(); ++i)
        rank += singular[i] > tolerance;
    return rank;
}

Mat svd_solve(const Mat &a, const Mat &b) {
    Eigen::JacobiSVD<Mat> svd(a, Eigen::ComputeThinU | Eigen::ComputeThinV);
    svd.setThreshold(std::max(a.rows(), a.cols()) * std::numeric_limits<double>::epsilon());
    return svd.solve(b);
}

double median(std::vector<double> value) {
    std::sort(value.begin(), value.end());
    if (value.empty())
        return std::numeric_limits<double>::quiet_NaN();
    std::size_t k = value.size() / 2;
    return value.size() % 2 ? value[k] : (value[k - 1] + value[k]) / 2.;
}

bool valid_linear(const Eigen::Matrix2d &a) {
    Eigen::JacobiSVD<Eigen::Matrix2d> svd(a);
    return a.determinant() > 0. && svd.singularValues().minCoeff() >= .5 &&
           svd.singularValues().maxCoeff() <= 2.;
}

bool fit_affine(const std::vector<Point> &x, const std::vector<Point> &y, Matrix3 &out) {
    Mat design(x.size(), 3);
    Mat targets = points_matrix(y);
    for (int i = 0; i < design.rows(); ++i) {
        design(i, 0) = x[i][0];
        design(i, 1) = x[i][1];
        design(i, 2) = 1.;
    }
    if (numpy_rank(design) < 3)
        return false;
    Mat c = svd_solve(design, targets);
    Eigen::Matrix2d linear = c.topRows(2).transpose();
    if (!valid_linear(linear))
        return false;
    out = {c(0, 0), c(1, 0), c(2, 0), c(0, 1), c(1, 1), c(2, 1), 0., 0., 1.};
    return true;
}

bool cpd_register(const std::vector<Point> &x, const std::vector<Point> &y, const Matrix3 &initial,
                  Matrix3 &out) {
    Mat xx = points_matrix(x), yy = points_matrix(y);
    Vec2 center = (xx.colwise().sum() + yy.colwise().sum()).transpose() / (x.size() + y.size());
    double squared = (xx.rowwise() - center.transpose()).squaredNorm() +
                     (yy.rowwise() - center.transpose()).squaredNorm();
    double scale = std::sqrt(squared / (2. * (x.size() + y.size())));
    if (scale < 1e-8)
        return false;
    Mat a = (xx.rowwise() - center.transpose()) / scale;
    Mat b = (yy.rowwise() - center.transpose()) / scale;
    Eigen::Matrix2d linear;
    linear << initial[0], initial[1], initial[3], initial[4];
    Vec2 translation = (linear * center + Vec2(initial[2], initial[5]) - center) / scale;
    Mat moved = (a * linear.transpose()).rowwise() + translation.transpose();
    double variance = 0.;
    for (int i = 0; i < a.rows(); ++i)
        for (int j = 0; j < b.rows(); ++j)
            variance += (moved.row(i) - b.row(j)).squaredNorm();
    variance = std::max(variance / (2. * a.rows() * b.rows()), 1e-8);
    for (int iteration = 0; iteration < 100; ++iteration) {
        Mat p(a.rows(), b.rows());
        for (int i = 0; i < a.rows(); ++i)
            for (int j = 0; j < b.rows(); ++j)
                p(i, j) = std::exp(-(moved.row(i) - b.row(j)).squaredNorm() / (2. * variance));
        double constant = 2. * std::acos(-1.) * variance * (.1 / .9) * x.size() / y.size();
        for (int j = 0; j < p.cols(); ++j)
            p.col(j) /= p.col(j).sum() + constant;
        Vec p1 = p.rowwise().sum(), pt1 = p.colwise().sum().transpose();
        double mass = p1.sum();
        if (mass < 1e-8)
            return false;
        Vec2 ma = a.transpose() * p1 / mass, mb = b.transpose() * pt1 / mass;
        Mat ac = a.rowwise() - ma.transpose(), bc = b.rowwise() - mb.transpose();
        Eigen::Matrix2d left = ac.transpose() * p1.asDiagonal() * ac;
        Eigen::Matrix2d cross = ac.transpose() * p * bc;
        if (numpy_rank(left) < 2)
            return false;
        Eigen::Matrix2d coefficient = left.partialPivLu().solve(cross);
        linear = coefficient.transpose();
        translation = mb - coefficient.transpose() * ma;
        moved = (a * coefficient).rowwise() + translation.transpose();
        double target_term = 0.;
        for (int j = 0; j < bc.rows(); ++j)
            target_term += pt1[j] * bc.row(j).squaredNorm();
        double updated =
            std::max((target_term - (cross.transpose() * coefficient).trace()) / (mass * 2.), 1e-8);
        double relative = std::abs(updated - variance) / std::max(variance, 1e-8);
        variance = updated;
        if (relative < 1e-5)
            break;
    }
    if (!valid_linear(linear))
        return false;
    translation = scale * translation + center - linear * center;
    out = {linear(0, 0), linear(0, 1), translation[0],
           linear(1, 0), linear(1, 1), translation[1],
           0.,           0.,           1.};
    return true;
}
} // namespace

Matrix3 identity_matrix() { return {1., 0., 0., 0., 1., 0., 0., 0., 1.}; }
Point box_center(const Box &b) { return {(b[0] + b[2]) / 2., (b[1] + b[3]) / 2.}; }
Point transform_point(const Point &p, const Matrix3 &h) {
    return {p[0] * h[0] + p[1] * h[1] + h[2], p[0] * h[3] + p[1] * h[4] + h[5]};
}

std::vector<std::pair<int, int>> rectangular_assignment(const std::vector<double> &input, int rows,
                                                        int columns) {
    if (rows < 0 || columns < 0 || input.size() != static_cast<std::size_t>(rows) * columns)
        throw std::invalid_argument("Malformed rectangular assignment matrix");
    if (!rows || !columns)
        return {};
    bool transpose = rows > columns;
    int n = transpose ? columns : rows, m = transpose ? rows : columns;
    auto cost = [&](int i, int j) {
        return transpose ? input[j * columns + i] : input[i * columns + j];
    };
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> u(n, 0.), v(m, 0.), shortest(m);
    std::vector<int> path(m), col_for_row(n, -1), row_for_col(m, -1), remaining(m);
    std::vector<bool> sr(n), sc(m);
    for (int current = 0; current < n; ++current) {
        std::fill(sr.begin(), sr.end(), false);
        std::fill(sc.begin(), sc.end(), false);
        std::fill(shortest.begin(), shortest.end(), infinity);
        std::iota(remaining.rbegin(), remaining.rend(), 0);
        int count = m, i = current, sink = -1;
        double minimum = 0.;
        while (sink < 0) {
            sr[i] = true;
            int index = -1;
            double lowest = infinity;
            for (int k = 0; k < count; ++k) {
                int j = remaining[k];
                double candidate = minimum + cost(i, j) - u[i] - v[j];
                if (candidate < shortest[j]) {
                    path[j] = i;
                    shortest[j] = candidate;
                }
                if (shortest[j] < lowest || (shortest[j] == lowest && row_for_col[j] < 0)) {
                    lowest = shortest[j];
                    index = k;
                }
            }
            if (index < 0 || !std::isfinite(lowest))
                throw std::runtime_error("Infeasible rectangular assignment");
            minimum = lowest;
            int j = remaining[index];
            if (row_for_col[j] < 0)
                sink = j;
            else
                i = row_for_col[j];
            sc[j] = true;
            remaining[index] = remaining[--count];
        }
        u[current] += minimum;
        for (int k = 0; k < n; ++k)
            if (sr[k] && k != current)
                u[k] += minimum - shortest[col_for_row[k]];
        for (int j = 0; j < m; ++j)
            if (sc[j])
                v[j] -= minimum - shortest[j];
        for (int j = sink;;) {
            int i = path[j], previous = col_for_row[i];
            row_for_col[j] = i;
            col_for_row[i] = j;
            if (i == current)
                break;
            j = previous;
        }
    }
    std::vector<std::pair<int, int>> result;
    for (int i = 0; i < n; ++i)
        result.emplace_back(transpose ? col_for_row[i] : i, transpose ? i : col_for_row[i]);
    std::sort(result.begin(), result.end());
    return result;
}

ConstellationMatch constellation_match(const std::vector<Point> &x, const std::vector<Point> &y,
                                       const std::vector<Point> &scale,
                                       const std::vector<double> &cosine, const Matrix3 &h) {
    std::size_t cells = x.size() * y.size();
    if (scale.size() != cells || cosine.size() != cells)
        throw std::invalid_argument("Constellation pair axes differ");
    ConstellationMatch out;
    out.d2.resize(cells);
    std::vector<double> costs(cells);
    for (int i = 0; i < static_cast<int>(x.size()); ++i) {
        Point moved = transform_point(x[i], h);
        for (int j = 0; j < static_cast<int>(y.size()); ++j) {
            int k = i * y.size() + j;
            double dx = (moved[0] - y[j][0]) / scale[k][0], dy = (moved[1] - y[j][1]) / scale[k][1];
            out.d2[k] = dx * dx + dy * dy;
            costs[k] = std::min(out.d2[k], 9.) + (1. - cosine[k]);
        }
    }
    auto assignments = rectangular_assignment(costs, x.size(), y.size());
    double total = 0.;
    for (auto pair : assignments) {
        int k = pair.first * y.size() + pair.second;
        total += costs[k];
        if (out.d2[k] <= 4. && cosine[k] >= 0.)
            out.pairs.push_back(pair);
    }
    out.score =
        assignments.empty() ? std::numeric_limits<double>::quiet_NaN() : total / assignments.size();
    return out;
}

Field residual_field(const std::vector<Point> &x, const std::vector<Point> &y, const Point &query,
                     const Point &size) {
    Field out;
    out.donors = x.size();
    if (x.size() != y.size())
        throw std::invalid_argument("Residual donor axes differ");
    if (x.size() < 4) {
        out.reason = "fewer_than_four_other_pairs";
        return out;
    }
    Mat xx = points_matrix(x), yy = points_matrix(y);
    Eigen::RowVector2d center = xx.colwise().mean();
    double scale = std::max(std::sqrt((xx.rowwise() - center).squaredNorm() / (2. * x.size())), 1.);
    Mat design(x.size(), 3);
    design.leftCols(2) = (xx.rowwise() - center) / scale;
    design.col(2).setOnes();
    if (numpy_rank(design) != 3) {
        out.reason = "rank_deficient_design";
        return out;
    }
    Eigen::Matrix3d inverse = (design.transpose() * design).inverse();
    Mat influence = design * inverse;
    Vec leverage = (influence.array() * design.array()).rowwise().sum();
    if ((1. - leverage.array() <= 1e-8).any()) {
        out.reason = "rank_deficient_deletion";
        return out;
    }
    Mat residual = yy - xx;
    Mat coefficients = inverse * design.transpose() * residual;
    Mat error = residual - design * coefficients;
    Eigen::Vector3d z((query[0] - center[0]) / scale, (query[1] - center[1]) / scale, 1.);
    Mat means(x.size(), 2);
    for (int i = 0; i < means.rows(); ++i) {
        Mat deleted = coefficients - influence.row(i).transpose() * error.row(i) / (1. - leverage[i]);
        means.row(i) = z.transpose() * deleted;
    }
    Mat centered = means.rowwise() - means.colwise().mean();
    Eigen::Matrix2d jackknife = (x.size() - 1.) / x.size() * (centered.transpose() * centered);
    Vec2 shift = coefficients.transpose() * z;
    Eigen::Matrix2d normalized = jackknife + shift * shift.transpose();
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            normalized(i, j) /= size[i] * size[j];
    Eigen::Matrix2d symmetric = (normalized + normalized.transpose()).eval() / 2.;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eigen(symmetric);
    Vec2 values = eigen.eigenvalues().cwiseMax(0.).cwiseMin(1.);
    Eigen::Matrix2d covariance =
        eigen.eigenvectors() * values.asDiagonal() * eigen.eigenvectors().transpose();
    out.available = true;
    out.reason = "available";
    out.shift = {shift[0], shift[1]};
    out.covariance = {covariance(0, 0), covariance(0, 1), covariance(1, 0), covariance(1, 1)};
    out.variance = covariance.trace() / 2.;
    return out;
}

std::vector<float> profile_overlap(const Box &box, const std::vector<Box> &dets, double variance,
                                   const std::vector<float> &original) {
    if (dets.size() != original.size())
        throw std::invalid_argument("Overlap row size differs");
    std::vector<float> result = original;
    if (variance <= 1e-12)
        return result;
    double w = box[2] - box[0], h = box[3] - box[1];
    for (int j = 0; j < static_cast<int>(dets.size()); ++j) {
        const Box &d = dets[j];
        double dx = (d[0] + d[2]) / 2. - (box[0] + box[2]) / 2.;
        double dy = (d[1] + d[3]) / 2. - (box[1] + box[3]) / 2.;
        double nx = dx / w, ny = dy / h;
        double distance = nx * nx / variance + ny * ny / variance;
        double best = original[j], area = (d[2] - d[0]) * (d[3] - d[1]);
        for (double alpha : {.25, .5, .75, 1.}) {
            double left = std::max(box[0] + alpha * dx, d[0]), top = std::max(box[1] + alpha * dy, d[1]);
            double right = std::min(box[2] + alpha * dx, d[2]),
                   bottom = std::min(box[3] + alpha * dy, d[3]);
            double intersection = std::max(0., right - left) * std::max(0., bottom - top);
            double overlap = intersection / (w * h + area - intersection + 1e-7);
            best = std::max(best, overlap - .1 * alpha * alpha * distance);
        }
        result[j] = static_cast<float>(best);
    }
    return result;
}

CPDResult estimate_cpd(const std::vector<Box> &old_boxes, const std::vector<Box> &new_boxes,
                       const Matrix3 &original) {
    CPDResult result;
    result.matrix = original;
    int n = old_boxes.size(), m = new_boxes.size();
    if (std::min(n, m) < 4) {
        result.reason = "fewer_than_four";
        return result;
    }
    std::vector<Point> x, y, scales(n * m);
    // Native detector boxes are float32. Preserve their center/size rounding
    // before the double precision transform and CPD fitting.
    auto native_center = [](const Box &box) -> Point {
        return {static_cast<float>((static_cast<float>(box[0]) + static_cast<float>(box[2])) / 2.f),
                static_cast<float>((static_cast<float>(box[1]) + static_cast<float>(box[3])) / 2.f)};
    };
    auto native_extent = [](double low, double high) {
        return std::max(static_cast<float>(high) - static_cast<float>(low), 1.f);
    };
    for (auto &box : old_boxes)
        x.push_back(native_center(box));
    for (auto &box : new_boxes)
        y.push_back(native_center(box));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j)
            scales[i * m + j] = {(native_extent(old_boxes[i][0], old_boxes[i][2]) +
                                  native_extent(new_boxes[j][0], new_boxes[j][2])) /
                                     2.f,
                                 (native_extent(old_boxes[i][1], old_boxes[i][3]) +
                                  native_extent(new_boxes[j][1], new_boxes[j][3])) /
                                     2.f};
    std::vector<double> cosine(n * m, 1.);
    auto initial = constellation_match(x, y, scales, cosine, original);
    std::vector<double> initial_errors;
    for (auto p : initial.pairs)
        initial_errors.push_back(std::sqrt(initial.d2[p.first * m + p.second]));
    if (initial.pairs.size() >= std::ceil(.8 * std::min(n, m)) && median(initial_errors) <= .5) {
        result.reason = "original_already_explains_set";
        return result;
    }
    Matrix3 centered = identity_matrix();
    for (auto p : y) {
        centered[2] += p[0] / m;
        centered[5] += p[1] / m;
    }
    for (auto p : x) {
        centered[2] -= p[0] / n;
        centered[5] -= p[1] / n;
    }
    std::vector<Matrix3> proposals;
    for (const Matrix3 &start : {original, centered}) {
        Matrix3 h;
        if (cpd_register(x, y, start, h))
            proposals.push_back(h);
    }
    ConstellationMatch best;
    Matrix3 chosen = original;
    bool exists = false;
    for (Matrix3 h : proposals) {
        for (int k = 0; k < 2; ++k) {
            auto match = constellation_match(x, y, scales, cosine, h);
            if (match.pairs.size() < 4)
                break;
            std::vector<Point> xx, yy;
            for (auto p : match.pairs) {
                xx.push_back(x[p.first]);
                yy.push_back(y[p.second]);
            }
            Matrix3 refined;
            if (!fit_affine(xx, yy, refined))
                break;
            h = refined;
        }
        auto match = constellation_match(x, y, scales, cosine, h);
        if (!exists || match.score < best.score) {
            best = match;
            chosen = h;
            exists = true;
        }
    }
    if (!exists) {
        result.reason = "no_valid_transform";
        return result;
    }
    result.score = best.score;
    result.support = best.pairs.size();
    if (result.support < std::max(4, static_cast<int>(std::ceil(.6 * std::min(n, m))))) {
        result.reason = "insufficient_consensus";
        return result;
    }
    std::vector<double> errors, baseline, heldout;
    for (auto p : best.pairs) {
        errors.push_back(std::sqrt(best.d2[p.first * m + p.second]));
        Point moved = transform_point(x[p.first], original), scale = scales[p.first * m + p.second];
        double dx = (moved[0] - y[p.second][0]) / scale[0], dy = (moved[1] - y[p.second][1]) / scale[1];
        baseline.push_back(std::sqrt(dx * dx + dy * dy));
    }
    for (int k = 0; k < static_cast<int>(best.pairs.size()); ++k) {
        std::vector<Point> xx, yy;
        for (int l = 0; l < static_cast<int>(best.pairs.size()); ++l)
            if (k != l) {
                xx.push_back(x[best.pairs[l].first]);
                yy.push_back(y[best.pairs[l].second]);
            }
        Matrix3 h;
        double error = std::numeric_limits<double>::infinity();
        if (fit_affine(xx, yy, h)) {
            auto p = best.pairs[k];
            Point moved = transform_point(x[p.first], h), scale = scales[p.first * m + p.second];
            double dx = (moved[0] - y[p.second][0]) / scale[0],
                   dy = (moved[1] - y[p.second][1]) / scale[1];
            error = std::sqrt(dx * dx + dy * dy);
        }
        heldout.push_back(error);
    }
    result.residual = median(errors);
    result.original_residual = median(baseline);
    result.loo_residual = median(heldout);
    result.accepted = result.residual <= 1. && result.loo_residual <= 1. &&
                      result.original_residual >= 2. && result.original_residual - result.residual >= 1.;
    result.reason = result.accepted ? "accepted" : "consensus_check";
    if (result.accepted)
        result.matrix = chosen;
    return result;
}
} // namespace cppmot
