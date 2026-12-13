#pragma once
#include "types.hpp"

namespace linalg {
enum class SolutionStatus { unique, infinite, inconsistent };
struct LinearSolution {
    SolutionStatus status;
    Vec particular;
    // All solutions: particular + sum(coefficients[i] * null_basis[i]).
    std::vector<Vec> null_basis;
};
LinearSolution solve(const Mat& a, const Vec& b, double tolerance = default_tolerance);
Vec forward_substitution(const Mat& lower, const Vec& b,
                         double tolerance = default_tolerance);
Vec back_substitution(const Mat& upper, const Vec& b,
                      double tolerance = default_tolerance);
// Requires m >= n and full column rank; uses Householder QR.
Vec least_squares(const Mat& a, const Vec& b, double tolerance = default_tolerance);
}
