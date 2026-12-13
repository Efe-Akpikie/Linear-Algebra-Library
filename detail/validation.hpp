#pragma once
#include "../include/linalg/types.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace linalg::detail {
// Internal helpers keep input validation and numerical thresholds consistent.

/// Reject nonpositive or nonfinite tolerances before any numerical work starts.
inline void tolerance(double t) {
    if (!(t > 0) || !std::isfinite(t))
        throw std::invalid_argument("tolerance must be positive and finite");
}
/// Reject NaN and infinity; an empty list is allowed by this low-level check.
inline void finite(const Vec& v) {
    for (double x : v) if (!std::isfinite(x))
        throw std::invalid_argument("entries must be finite");
}
/// Validate a scalar parameter such as a scale factor or rotation angle.
inline void scalar(double x) {
    if (!std::isfinite(x)) throw std::invalid_argument("scalar must be finite");
}
/// Require a nonempty vector containing only finite components.
inline void vector(const Vec& v) {
    if (v.empty()) throw std::invalid_argument("vector must not be empty");
    finite(v);
}
/// Validate two vectors and require the same number of components.
inline void same_size(const Vec& a, const Vec& b) {
    vector(a); vector(b);
    if (a.size() != b.size()) throw std::invalid_argument("vector dimensions must match");
}
/// Validate a nonempty rectangular finite matrix and return its column count.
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
/// Validate a square matrix and return its row/column count.
inline std::size_t square(const Mat& a) {
    const auto n = matrix(a);
    if (a.size() != n) throw std::invalid_argument("matrix must be square");
    return n;
}
/// Require two valid matrices to have equal row and column counts.
inline void same_shape(const Mat& a, const Mat& b) {
    const auto n = matrix(a), p = matrix(b);
    if (a.size() != b.size() || n != p)
        throw std::invalid_argument("matrix dimensions must match");
}
/// Return the largest absolute entry; callers validate the matrix first.
inline double magnitude(const Mat& a) {
    double value = 0;
    for (const auto& row : a) for (double x : row) value = std::max(value, std::abs(x));
    return value;
}
/// Convert a relative tolerance to an absolute cutoff using the matrix's scale.
inline double threshold(const Mat& a, double t) {
    tolerance(t);
    return magnitude(a) * t;
}
/// Internal elimination result, pairing the transformed matrix with its pivot columns.
struct Reduction {
    /// Echelon or reduced-echelon matrix, including any augmented columns.
    Mat matrix;
    /// pivots[row] identifies the pivot column for each nonzero coefficient row.
    std::vector<std::size_t> pivots;
};

/// Reduce a copy of a using partial pivoting; reduced selects RREF instead of REF.
/// Only the first coefficient_columns columns may supply pivots. Remaining columns
/// (such as b in [A | b]) undergo row operations without affecting pivot selection.
Reduction reduce(Mat a, std::size_t coefficient_columns, bool reduced, double tolerance);
}
