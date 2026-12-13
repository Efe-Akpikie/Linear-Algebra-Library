#include "include/linalg/solvers.hpp"
#include "include/linalg/decompositions.hpp"
#include "include/linalg/matrix.hpp"
#include "detail/validation.hpp"
#include <algorithm>
#include <utility>

namespace linalg {
LinearSolution solve(const Mat& a, const Vec& b, double tolerance) {
    const auto n = detail::matrix(a); detail::vector(b); detail::tolerance(tolerance);
    if (a.size() != b.size()) throw std::invalid_argument("one right-hand-side value is required per equation");
    Mat augmented = a;
    for (std::size_t i = 0; i < a.size(); ++i) augmented[i].push_back(b[i]);
    const auto reduction = detail::reduce(std::move(augmented), n, true, tolerance);
    double rhs_scale = 0;
    for (double x : b) rhs_scale = std::max(rhs_scale, std::abs(x));
    const double a_scale = detail::magnitude(a);
    if (a_scale > 0) rhs_scale /= a_scale;
    const double rhs_cutoff = tolerance*rhs_scale;
    for (std::size_t i = reduction.pivots.size(); i < a.size(); ++i)
        if (std::abs(reduction.matrix[i][n]) > rhs_cutoff)
            return {SolutionStatus::inconsistent, {}, {}};
    Vec particular(n, 0);
    for (std::size_t row = 0; row < reduction.pivots.size(); ++row)
        particular[reduction.pivots[row]] = reduction.matrix[row][n];
    auto basis = null_space(a, tolerance);
    const auto status = basis.empty() ? SolutionStatus::unique : SolutionStatus::infinite;
    return {status, std::move(particular), std::move(basis)};
}
namespace {
Vec triangular_solve(const Mat& a, const Vec& b, bool lower, double tolerance) {
    const auto n = detail::square(a); detail::vector(b);
    if (b.size() != n) throw std::invalid_argument("triangular solve dimensions do not match");
    const double cutoff = detail::threshold(a, tolerance);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            if ((lower ? j > i : j < i) && std::abs(a[i][j]) > cutoff)
                throw std::invalid_argument("matrix is not triangular in the required direction");
    Vec result(n, 0);
    for (std::size_t step = 0; step < n; ++step) {
        const std::size_t i = lower ? step : n-1-step;
        if (std::abs(a[i][i]) <= cutoff) throw std::domain_error("triangular matrix is singular at the requested tolerance");
        double value = b[i];
        if (lower) for (std::size_t j = 0; j < i; ++j) value -= a[i][j]*result[j];
        else for (std::size_t j = i+1; j < n; ++j) value -= a[i][j]*result[j];
        result[i] = value / a[i][i];
    }
    return result;
}
}
Vec forward_substitution(const Mat& lower, const Vec& b, double tolerance) {
    return triangular_solve(lower, b, true, tolerance);
}
Vec back_substitution(const Mat& upper, const Vec& b, double tolerance) {
    return triangular_solve(upper, b, false, tolerance);
}
Vec least_squares(const Mat& a, const Vec& b, double tolerance) {
    const auto n = detail::matrix(a), m = a.size(); detail::vector(b);
    if (m < n || b.size() != m) throw std::invalid_argument("least squares requires m >= n and b.size() == m");
    const auto qr = qr_decomposition(a, tolerance);
    const Vec transformed = multiply(transpose(qr.Q), b);
    Mat upper(n, Vec(n));
    Vec rhs(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::copy_n(qr.R[i].begin(), n, upper[i].begin());
        rhs[i] = transformed[i];
    }
    return back_substitution(upper, rhs, tolerance);
}
}
