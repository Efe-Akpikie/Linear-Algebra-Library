#pragma once
#include "../include/linalg/types.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace linalg::detail {
inline void tolerance(double t) {
    if (!(t > 0) || !std::isfinite(t))
        throw std::invalid_argument("tolerance must be positive and finite");
}
inline void finite(const Vec& v) {
    for (double x : v) if (!std::isfinite(x))
        throw std::invalid_argument("entries must be finite");
}
inline void scalar(double x) {
    if (!std::isfinite(x)) throw std::invalid_argument("scalar must be finite");
}
inline void vector(const Vec& v) {
    if (v.empty()) throw std::invalid_argument("vector must not be empty");
    finite(v);
}
inline void same_size(const Vec& a, const Vec& b) {
    vector(a); vector(b);
    if (a.size() != b.size()) throw std::invalid_argument("vector dimensions must match");
}
inline std::size_t matrix(const Mat& a) {
    if (a.empty() || a.front().empty())
        throw std::invalid_argument("matrix dimensions must be positive");
    const auto n = a.front().size();
    for (const auto& row : a) {
        if (row.size() != n) throw std::invalid_argument("matrix must be rectangular");
        finite(row);
    }
    return n;
}
inline std::size_t square(const Mat& a) {
    const auto n = matrix(a);
    if (a.size() != n) throw std::invalid_argument("matrix must be square");
    return n;
}
inline void same_shape(const Mat& a, const Mat& b) {
    const auto n = matrix(a), p = matrix(b);
    if (a.size() != b.size() || n != p)
        throw std::invalid_argument("matrix dimensions must match");
}
inline double magnitude(const Mat& a) {
    double value = 0;
    for (const auto& row : a) for (double x : row) value = std::max(value, std::abs(x));
    return value;
}
inline double threshold(const Mat& a, double t) {
    tolerance(t);
    return magnitude(a) * t;
}
struct Reduction {
    Mat matrix;
    std::vector<std::size_t> pivots;
};
// Only the first coefficient_columns columns may supply pivots.
Reduction reduce(Mat a, std::size_t coefficient_columns, bool reduced, double tolerance);
}
