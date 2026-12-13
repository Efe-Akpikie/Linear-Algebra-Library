// Compatibility wrappers for the original global API; prefer the linalg namespace in new code.

#include "linear_algebra_lib.h"
#include "detail/validation.hpp"
#include <utility>


// Preserve the old L/U output arguments with unpivoted LU.
// Without a permutation output, this overload must reject a missing diagonal pivot.
void lu_decomposition(const Mat& a, Mat& lower, Mat& upper) {
    const auto n = linalg::detail::square(a);
    const double cutoff = linalg::detail::threshold(a, linalg::default_tolerance);
    Mat l = linalg::identity(n), u = a;
    for (std::size_t k = 0; k < n; ++k) {
        if (std::abs(u[k][k]) <= cutoff)
            throw std::domain_error("legacy LU cannot pivot; use linalg::lu_decomposition(A)");
        for (std::size_t i = k+1; i < n; ++i) {
            l[i][k] = u[i][k]/u[k][k];
            for (std::size_t j = k+1; j < n; ++j) u[i][j] -= l[i][k]*u[k][j];
            u[i][k] = 0;
        }
    }
    lower = std::move(l); upper = std::move(u);
}

// Adapt complex eigenvalues to the original real-vector return type, rejecting non-real results.
Vec eigenvalues(const Mat& a) {
    const auto values = linalg::eigenvalues(a);
    const double cutoff = linalg::default_tolerance*linalg::detail::magnitude(a)*100;
    Vec real;
    for (const auto value : values) {
        if (std::abs(value.imag()) > cutoff)
            throw std::domain_error("complex eigenvalues require linalg::eigenvalues(A)");
        real.push_back(value.real());
    }
    return real;
}

// Adapt the status-aware simplex result to the original solution-only return type.
Vec simplex_method(const Mat& a, const Vec& b, const Vec& c) {
    auto result = linalg::simplex(a, b, c);
    if (result.status != linalg::SimplexStatus::optimal)
        throw std::domain_error("simplex did not find a finite optimum; use linalg::simplex for status details");
    return std::move(result.solution);
}
