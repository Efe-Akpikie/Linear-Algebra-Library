#pragma once
#include "types.hpp"

namespace linalg {
/// Classify A*x = b as having one solution, a family of solutions, or no solution.
enum class SolutionStatus {
    unique,       ///< Exactly one vector satisfies all equations.
    infinite,     ///< A particular solution plus free null-space directions describes every solution.
    inconsistent  ///< No vector satisfies all equations simultaneously.
};

/// Solution description for a possibly rectangular or singular linear system.
struct LinearSolution {
    /// Determines which of the solution fields can be used.
    SolutionStatus status;
    /// One valid solution; empty when the system is inconsistent.
    Vec particular;
    /// Directions for the solution family; empty for unique or inconsistent systems.
    /// All solutions: particular + sum(coefficients[i] * null_basis[i]).
    std::vector<Vec> null_basis;
};

/// Solve A*x = b by row reduction; b must have one entry per row of A.
/// Report inconsistent and underdetermined systems through status rather than exceptions.
LinearSolution solve(const Mat& a, const Vec& b, double tolerance = default_tolerance);

/// Solve a nonsingular lower-triangular system from the first equation to the last.
Vec forward_substitution(const Mat& lower, const Vec& b,
                         double tolerance = default_tolerance);

/// Solve a nonsingular upper-triangular system from the last equation to the first.
Vec back_substitution(const Mat& upper, const Vec& b,
                      double tolerance = default_tolerance);

/// Minimize ||A*x - b|| using Householder QR, without forming A^T*A.
/// Require m >= n and full column rank; rank deficiency throws std::domain_error.
Vec least_squares(const Mat& a, const Vec& b, double tolerance = default_tolerance);
}
