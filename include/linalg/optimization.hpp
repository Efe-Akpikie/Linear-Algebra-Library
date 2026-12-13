#pragma once
#include "types.hpp"

namespace linalg {
enum class SimplexStatus { optimal, infeasible, unbounded, iteration_limit };
struct SimplexResult {
    SimplexStatus status;
    Vec solution;
    double objective = 0;
    std::size_t iterations = 0;
};
// Maximize c^T*x subject to A*x <= b and x >= 0. Negative b is supported.
SimplexResult simplex(const Mat& a, const Vec& b, const Vec& c,
                      double tolerance = default_tolerance,
                      std::size_t max_iterations = 10000);
}
