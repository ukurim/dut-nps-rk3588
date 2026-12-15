#pragma once
#include <utility>
#include <vector>

namespace cppmot {
struct Assignment {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_rows;
    std::vector<int> unmatched_cols;
};
Assignment linear_assignment(const std::vector<double> &costs, int rows, int cols, double threshold);
} // namespace cppmot
