// Complex shifted QR eigenvalues and null-space-based eigenvectors for real matrices.

#include "include/linalg/decompositions.hpp"
#include "detail/validation.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace linalg {
namespace {

// Compute a complex vector's Euclidean norm using component magnitudes.
double complex_norm(const ComplexVec& v) {
    double length = 0;
    for (const auto& x : v) length = std::hypot(length, std::abs(x));
    return length;
}

// Construct an identity matrix for accumulating the unitary transformations in complex QR.
ComplexMat complex_identity(std::size_t n) {
    ComplexMat q(n, ComplexVec(n));
    for (std::size_t i = 0; i < n; ++i) q[i][i] = 1;
    return q;
}

// Build unit v for the complex Householder reflection H = I - 2*v*v*.
// Here * means conjugate transpose; an empty result means no reflection is needed.
ComplexVec reflector(ComplexVec v) {
    const double length = complex_norm(v);
    if (length == 0) return {};
    // Align the leading component's phase before adding its length to avoid cancellation.
    const Complex phase = std::abs(v[0]) == 0 ? Complex{1} : v[0]/std::abs(v[0]);
    v[0] += phase*length;
    const double divisor = complex_norm(v);
    for (auto& x : v) x /= divisor;
    return v;
}

// Apply H*A to a column range, embedding the reflector at the given row offset.
void left_reflect(ComplexMat& a, const ComplexVec& v, std::size_t start,
                  std::size_t first_col, std::size_t end_col) {
    for (std::size_t j = first_col; j < end_col; ++j) {
        Complex coefficient = 0;
        for (std::size_t k = 0; k < v.size(); ++k) coefficient += std::conj(v[k])*a[start+k][j];
        for (std::size_t k = 0; k < v.size(); ++k) a[start+k][j] -= 2.0*v[k]*coefficient;
    }
}

// Apply A*H to all rows, embedding the reflector at the given column offset.
void right_reflect(ComplexMat& a, const ComplexVec& v, std::size_t start) {
    for (auto& row : a) {
        Complex coefficient = 0;
        for (std::size_t k = 0; k < v.size(); ++k) coefficient += row[start+k]*v[k];
        for (std::size_t k = 0; k < v.size(); ++k) row[start+k] -= 2.0*coefficient*std::conj(v[k]);
    }
}

// Use similarity reflections to zero entries below the first subdiagonal.
// Applying the same reflection from both sides preserves the eigenvalues.
void hessenberg(ComplexMat& h) {
    const auto n = h.size();
    for (std::size_t k = 0; k+2 < n; ++k) {
        ComplexVec column(n-k-1);
        for (std::size_t i = k+1; i < n; ++i) column[i-k-1] = h[i][k];
        const auto v = reflector(std::move(column));
        if (v.empty()) continue;
        left_reflect(h, v, k+1, k, n);
        right_reflect(h, v, k+1);
        for (std::size_t i = k+2; i < n; ++i) h[i][k] = 0;
    }
}

// Find eigenvalues by shifted QR, deflating the trailing row as each value converges.
ComplexVec qr_values(const Mat& a, double tolerance, std::size_t max_iterations) {
    const auto n = detail::square(a); detail::tolerance(tolerance);
    const double magnitude = detail::magnitude(a);
    ComplexVec values(n);
    if (magnitude == 0) return values;
    ComplexMat h(n, ComplexVec(n));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) h[i][j] = a[i][j]/magnitude;
    hessenberg(h);
    // Only the leading active*active block still needs iteration; the rest has converged.
    std::size_t active = n, iterations = 0, since_deflation = 0;
    while (active > 1) {
        const std::size_t last = active-1;
        const double local_scale = std::abs(h[last-1][last-1]) + std::abs(h[last][last]);
        // A tiny final subdiagonal entry decouples the last row, exposing its eigenvalue.
        if (std::abs(h[last][last-1]) <= tolerance*std::max(1.0, local_scale)) {
            h[last][last-1] = 0;
            values[last] = h[last][last]*magnitude;
            --active;
            since_deflation = 0;
            continue;
        }
        if (iterations++ >= max_iterations)
            throw std::runtime_error("eigenvalue QR iteration did not converge; increase max_iterations or tolerance");
        ++since_deflation;
        // Choose the eigenvalue of the trailing 2*2 block closest to the bottom-right entry as a shift.
        const Complex aa = h[last-1][last-1], bb = h[last-1][last];
        const Complex cc = h[last][last-1], dd = h[last][last];
        const Complex midpoint = (aa+dd)/2.0;
        const Complex root = std::sqrt((aa-dd)*(aa-dd)/4.0 + bb*cc);
        const Complex first = midpoint+root, second = midpoint-root;
        Complex shift = std::abs(first-dd) < std::abs(second-dd) ? first : second;
        // Occasionally break a stalled shift cycle deterministically.
        if (since_deflation % 40 == 0) shift += Complex{0.75, 0.25}*std::abs(cc);
        // Factor H - shift*I = Q*R using complex Householder reflections.
        ComplexMat r(active, ComplexVec(active)), q = complex_identity(active);
        for (std::size_t i = 0; i < active; ++i)
            for (std::size_t j = 0; j < active; ++j) r[i][j] = h[i][j] - (i == j ? shift : Complex{});
        for (std::size_t k = 0; k < active; ++k) {
            ComplexVec column(active-k);
            for (std::size_t i = k; i < active; ++i) column[i-k] = r[i][k];
            const auto v = reflector(std::move(column));
            if (v.empty()) continue;
            left_reflect(r, v, k, k, active);
            right_reflect(q, v, k);
        }
        // Update H = R*Q + shift*I, a similarity transformation with unchanged eigenvalues.
        // Entries below the first subdiagonal are roundoff and are explicitly cleared.
        for (std::size_t i = 0; i < active; ++i)
            for (std::size_t j = 0; j < active; ++j) {
                Complex value = i == j ? shift : Complex{};
                for (std::size_t k = 0; k < active; ++k) value += r[i][k]*q[k][j];
                h[i][j] = i > j+1 ? Complex{} : value;
            }
    }
    values[0] = h[0][0]*magnitude;
    return values;
}

// Find an orthonormal complex basis of null(A - lambda*I) by row reduction.
std::vector<ComplexVec> eigenspace(const Mat& a, Complex lambda, double tolerance, double magnitude) {
    const auto n = a.size();
    ComplexMat r(n, ComplexVec(n));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            r[i][j] = a[i][j]/magnitude - (i == j ? lambda/magnitude : Complex{});
    // Allow for the eigenvalue's approximation error when deciding which pivots are zero.
    const double cutoff = 100*tolerance*std::max(1.0, std::abs(lambda/magnitude));
    std::vector<std::size_t> pivots;
    std::size_t row = 0;
    for (std::size_t col = 0; col < n && row < n; ++col) {
        std::size_t pivot = row;
        for (std::size_t i = row+1; i < n; ++i)
            if (std::abs(r[i][col]) > std::abs(r[pivot][col])) pivot = i;
        if (std::abs(r[pivot][col]) <= cutoff) continue;
        std::swap(r[row], r[pivot]);
        const Complex divisor = r[row][col];
        for (std::size_t j = col; j < n; ++j) r[row][j] /= divisor;
        for (std::size_t i = 0; i < n; ++i) if (i != row) {
            const Complex factor = r[i][col];
            for (std::size_t j = col+1; j < n; ++j) r[i][j] -= factor*r[row][j];
            r[i][col] = 0;
        }
        pivots.push_back(col);
        ++row;
    }
    // Each free variable yields one eigenvector; remove overlaps to orthogonalize the basis.
    std::vector<ComplexVec> basis;
    for (std::size_t free = 0; free < n; ++free) {
        if (std::find(pivots.begin(), pivots.end(), free) != pivots.end()) continue;
        ComplexVec v(n);
        v[free] = 1;
        for (std::size_t i = 0; i < pivots.size(); ++i) v[pivots[i]] = -r[i][free];
        for (const auto& q : basis) {
            Complex coefficient = 0;
            for (std::size_t i = 0; i < n; ++i) coefficient += std::conj(q[i])*v[i];
            for (std::size_t i = 0; i < n; ++i) v[i] -= coefficient*q[i];
        }
        const double length = complex_norm(v);
        for (auto& x : v) x /= length;
        basis.push_back(std::move(v));
    }
    if (basis.empty()) throw std::runtime_error("could not resolve an eigenvector at the requested tolerance");
    return basis;
}
}

// Public values-only entry point: skip the extra work of building eigenvectors.
ComplexVec eigenvalues(const Mat& a, double tolerance, std::size_t max_iterations) {
    return qr_values(a, tolerance, max_iterations);
}

// Associate each eigenvalue with a unit vector from its eigenspace.
EigenResult eigendecomposition(const Mat& a, double tolerance, std::size_t max_iterations) {
    EigenResult result{qr_values(a, tolerance, max_iterations), {}, true};
    const auto n = a.size();
    result.vectors.assign(n, ComplexVec(n));
    const double magnitude = detail::magnitude(a);
    if (magnitude == 0) { result.vectors = complex_identity(n); return result; }
    // Numerically repeated values share one eigenspace, which may have several independent vectors.
    std::vector<bool> assigned(n, false);
    for (std::size_t j = 0; j < n; ++j) {
        if (assigned[j]) continue;
        std::vector<std::size_t> group;
        for (std::size_t k = j; k < n; ++k)
            if (!assigned[k] && std::abs((result.values[k]-result.values[j])/magnitude) <= 100*tolerance)
                group.push_back(k);
        Complex representative = 0;
        for (auto k : group) representative += result.values[k]/static_cast<double>(group.size());
        const auto basis = eigenspace(a, representative, tolerance, magnitude);
        // Fewer independent vectors than repeated values indicates a defective eigenvalue.
        // Repeat valid basis vectors as needed and report that a full eigenbasis was not found.
        if (basis.size() < group.size()) result.has_full_eigenbasis = false;
        for (std::size_t k = 0; k < group.size(); ++k) {
            const auto column = group[k];
            assigned[column] = true;
            for (std::size_t i = 0; i < n; ++i) result.vectors[i][column] = basis[k % basis.size()][i];
        }
    }
    return result;
}

// Convenience entry point returning just the eigenvector columns.
ComplexMat eigenvectors(const Mat& a, double tolerance, std::size_t max_iterations) {
    return eigendecomposition(a, tolerance, max_iterations).vectors;
}
}
