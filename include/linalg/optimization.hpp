#pragma once
#include "types.hpp"

namespace linalg {
/// Possible outcomes of maximizing a linear objective over the feasible region.
enum class SimplexStatus {
    optimal,        ///< A feasible solution attaining a finite maximum was found.
    infeasible,     ///< No nonnegative vector satisfies all constraints.
    unbounded,      ///< Feasible objective values can grow without a finite upper bound.
    iteration_limit ///< The shared pivot budget was exhausted before a final answer was found.
};

/// Outcome of the two-phase simplex algorithm, including the work performed.
struct SimplexResult {
    /// Whether a finite optimum, infeasibility, unboundedness, or the pivot limit was reached.
    SimplexStatus status;
    /// Optimal nonnegative variables; empty for every nonoptimal status.
    Vec solution;
    /// Optimal c^T*x; +infinity if unbounded, or NaN for other nonoptimal outcomes.
    double objective = 0;
    /// Total pivots across both phases, including artificial-variable cleanup.
    std::size_t iterations = 0;
};

/// Maximize c^T*x subject to A*x <= b and x >= 0, including negative bounds in b.
/// A has one row per bound and one column per variable; empty constraints are allowed.
/// Both phases share max_iterations. Infeasible/unbounded problems return a status.
SimplexResult simplex(const Mat& a, const Vec& b, const Vec& c,
                      double tolerance = default_tolerance,
                      std::size_t max_iterations = 10000);
}
