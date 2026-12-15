#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace cppmot {
using Point = std::array<double, 2>;
using Box = std::array<double, 4>;
using Matrix3 = std::array<double, 9>;

struct Field {
    bool available = false;
    Point shift{};
    std::array<double, 4> covariance{};
    double variance = 0.;
    int donors = 0;
    std::string reason;
};

struct ConstellationMatch {
    std::vector<std::pair<int, int>> pairs;
    double score = 0.;
    std::vector<double> d2;
};

struct CPDResult {
    Matrix3 matrix{};
    bool accepted = false;
    std::string reason;
    int support = 0;
    double score = 0.;
    double residual = 0.;
    double original_residual = 0.;
    double loo_residual = 0.;
};

std::vector<std::pair<int, int>> rectangular_assignment(const std::vector<double> &cost, int rows,
                                                        int columns);
Point box_center(const Box &box);
Point transform_point(const Point &point, const Matrix3 &matrix);
Matrix3 identity_matrix();
ConstellationMatch constellation_match(const std::vector<Point> &x, const std::vector<Point> &y,
                                       const std::vector<Point> &pair_scales,
                                       const std::vector<double> &cosine, const Matrix3 &matrix);
Field residual_field(const std::vector<Point> &x, const std::vector<Point> &y, const Point &query,
                     const Point &size);
std::vector<float> profile_overlap(const Box &box, const std::vector<Box> &detections, double variance,
                                   const std::vector<float> &original);
// The deployed 640 pipeline supplies a constant unit appearance feature,
// yielding cosine one for every pair in both CPD starts and acceptance tests.
CPDResult estimate_cpd(const std::vector<Box> &old_boxes, const std::vector<Box> &new_boxes,
                       const Matrix3 &original);
} // namespace cppmot
