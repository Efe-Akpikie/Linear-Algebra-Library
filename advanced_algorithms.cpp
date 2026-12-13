// LU, Gram-Schmidt, Householder QR, and Cholesky decompositions.

#include "include/linalg/decompositions.hpp"
#include "include/linalg/matrix.hpp"
#include "include/linalg/vector.hpp"
#include "include/linalg/solvers.hpp"
#include "detail/validation.hpp"
#include <algorithm>
#include <numeric>
#include <utility>

namespace linalg {

// Build P*A = L*U, recording row swaps and elimination multipliers for reuse.
LUResult lu_decomposition(const Mat& a, double tolerance) {
    const auto n = detail::square(a);
    const double cutoff = detail::threshold(a, tolerance);
    LUResult result{identity(n), a, std::vector<std::size_t>(n), 0, tolerance};
    std::iota(result.permutation.begin(), result.permutation.end(), std::size_t{0});
    for (std::size_t k = 0; k < n; ++k) {
        // Partial pivoting chooses the largest available entry in the current column.
        std::size_t pivot = k;
        for (std::size_t i = k+1; i < n; ++i)
            if (std::abs(result.U[i][k]) > std::abs(result.U[pivot][k])) pivot = i;
        if (std::abs(result.U[pivot][k]) <= cutoff)
            throw std::domain_error("LU requires a nonsingular matrix at the requested tolerance");
        if (pivot != k) {
            std::swap(result.U[pivot], result.U[k]);
            std::swap(result.permutation[pivot], result.permutation[k]);
            // Earlier multipliers belong to the swapped rows, so their entries in L must move too.
            for (std::size_t j = 0; j < k; ++j) std::swap(result.L[pivot][j], result.L[k][j]);
            ++result.swaps;
        }
        // Store each elimination multiplier in L and apply the elimination to U.
        for (std::size_t i = k+1; i < n; ++i) {
            const double factor = result.U[i][k] / result.U[k][k];
            result.L[i][k] = factor;
            result.U[i][k] = 0;
            for (std::size_t j = k+1; j < n; ++j) result.U[i][j] -= factor*result.U[k][j];
        }
    }
    return result;
}

// Solve the original system with the stored permutation and triangular factors.
Vec LUResult::solve(const Vec& b) const {
    const auto n = detail::square(L);
    if (detail::square(U) != n || permutation.size() != n || b.size() != n)
        throw std::invalid_argument("invalid LU factorization or right-hand side dimensions");
    detail::vector(b);
    Vec permuted(n);
    // The result fields are public; reject invalid or repeated row indices before indexing b.
    std::vector<bool> seen(n, false);
    for (std::size_t i = 0; i < n; ++i) {
        if (permutation[i] >= n || seen[permutation[i]])
            throw std::invalid_argument("LU permutation must contain each row exactly once");
        seen[permutation[i]] = true;
        permuted[i] = b[permutation[i]];
    }
    // First solve L*y = P*b, then solve U*x = y; A does not need to be factored again.
    return back_substitution(U, forward_substitution(L, permuted, tolerance), tolerance);
}

// Turn row vectors into an orthonormal basis, discarding numerically dependent rows.
Mat gram_schmidt(const Mat& vectors, double tolerance) {
    detail::matrix(vectors); detail::tolerance(tolerance);
    Mat basis;
    for (const auto& input : vectors) {
        double largest = 0;
        for (double x : input) largest = std::max(largest, std::abs(x));
        if (largest == 0) continue;
        // Normalize first so the dependence test measures direction rather than input length.
        Vec v = normalize(input);
        // Subtract each existing basis direction twice to reduce accumulated roundoff.
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& q : basis) {
                const double coefficient = dot(v, q);
                for (std::size_t j = 0; j < v.size(); ++j) v[j] -= coefficient*q[j];
            }
        const double length = norm(v); // Compute once, before changing components.
        // A negligible remainder means this row contributes no new independent direction.
        if (length <= tolerance) continue;
        for (auto& x : v) x /= length;
        basis.push_back(std::move(v));
    }
    return basis;
}

// Use orthogonal Householder reflections to eliminate entries below the diagonal.
QRResult qr_decomposition(const Mat& a, double tolerance) {
    const auto n = detail::matrix(a), m = a.size(); detail::tolerance(tolerance);
    Mat q = identity(m), r = a;
    const double magnitude = detail::magnitude(a);
    if (magnitude == 0) return {std::move(q), std::move(r)};
    // Work on a scaled copy to limit intermediate magnitudes; restore R's scale at the end.
    for (auto& row : r) for (auto& x : row) x /= magnitude;
    for (std::size_t k = 0; k < std::min(m, n); ++k) {
        Vec v(m-k);
        for (std::size_t i = k; i < m; ++i) v[i-k] = r[i][k];
        const double length = norm(v);
        if (length == 0) continue;
        // Choose the reflector sign to avoid subtracting nearly equal leading components.
        v[0] += std::copysign(length, v[0]);
        v = normalize(v);
        // Apply H = I - 2*v*v^T from the left to remove the column tail in R.
        for (std::size_t j = k; j < n; ++j) {
            double coefficient = 0;
            for (std::size_t i = k; i < m; ++i) coefficient += v[i-k]*r[i][j];
            for (std::size_t i = k; i < m; ++i) r[i][j] -= 2*v[i-k]*coefficient;
        }
        // Accumulate Q from the right using the same reflection, preserving A = Q*R.
        for (std::size_t i = 0; i < m; ++i) {
            double coefficient = 0;
            for (std::size_t j = k; j < m; ++j) coefficient += q[i][j]*v[j-k];
            for (std::size_t j = k; j < m; ++j) q[i][j] -= 2*coefficient*v[j-k];
        }
        for (std::size_t i = k+1; i < m; ++i) r[i][k] = 0;
    }
    for (auto& row : r) for (auto& x : row) x *= magnitude;
    return {std::move(q), std::move(r)};
}

// Build the lower-triangular square-root factor of a symmetric positive-definite matrix.
Mat cholesky(const Mat& a, double tolerance) {
    const auto n = detail::square(a);
    const double cutoff = detail::threshold(a, tolerance), magnitude = detail::magnitude(a);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (std::abs(a[i][j] - a[j][i]) > cutoff)
                throw std::domain_error("Cholesky requires a symmetric matrix");
    if (magnitude == 0) throw std::domain_error("Cholesky requires positive definiteness");
    Mat lower = zeros(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            // Subtract the contribution from previously computed columns of L.
            double value = a[i][j] / magnitude;
            for (std::size_t k = 0; k < j; ++k) value -= lower[i][k]*lower[j][k];
            // A diagonal remainder must be positive before taking its square root.
            if (i == j) {
                if (value <= tolerance) throw std::domain_error("Cholesky requires positive definiteness at the requested tolerance");
                lower[i][j] = std::sqrt(value);
            } else lower[i][j] = value / lower[j][j];
        }
    // Factoring A/magnitude scales L by sqrt(magnitude), rather than magnitude.
    const double factor = std::sqrt(magnitude);
    for (auto& row : lower) for (auto& x : row) x *= factor;
    return lower;
}
}
