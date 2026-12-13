#pragma once
#include "types.hpp"

namespace linalg {
/// A reusable pivoted LU factorization of a nonsingular square matrix: P*A = L*U.
struct LUResult {
    /// Unit lower-triangular L and upper-triangular U, both n*n.
    Mat L, U;
    /// Row i of P*A is row permutation[i] of the original matrix A.
    std::vector<std::size_t> permutation;
    /// Number of row exchanges performed during factorization.
    int swaps = 0;
    /// Relative tolerance retained for subsequent triangular solves.
    double tolerance = default_tolerance;

    /// Solve A*x = b using these factors: permute b, solve L*y = P*b, then U*x = y.
    /// Reuse this method for multiple right-hand sides without refactoring A.
    Vec solve(const Vec& b) const;
};

/// Factor a square matrix using partial pivoting; singular matrices throw std::domain_error.
LUResult lu_decomposition(const Mat& a, double tolerance = default_tolerance);

/// Build an orthonormal basis for the span of the input ROW vectors.
/// Modified Gram-Schmidt makes two projection passes; dependent and zero rows are omitted.
Mat gram_schmidt(const Mat& vectors, double tolerance = default_tolerance);

/// Full QR factorization of an m*n matrix: A = Q*R and transpose(Q)*Q = I.
struct QRResult {
    /// Orthogonal Q (m*m) and upper-trapezoidal R (m*n).
    Mat Q, R;
};

/// Use Householder reflections to factor tall, wide, or rank-deficient matrices.
QRResult qr_decomposition(const Mat& a, double tolerance = default_tolerance);

/// Return lower-triangular L such that A = L*transpose(L).
/// Throw std::domain_error unless A is symmetric positive-definite at the given tolerance.
Mat cholesky(const Mat& a, double tolerance = default_tolerance);

/// Complex eigenpairs of a real square matrix, with matching value/vector ordering.
struct EigenResult {
    /// Eigenvalues, including multiplicities; their order is unspecified.
    ComplexVec values;
    /// Unit eigenvectors in COLUMNS: vectors[row][j] belongs to values[j].
    ComplexMat vectors;
    /// Numerical estimate of whether n independent eigenvectors were found.
    /// False indicates a defective matrix at this tolerance; some columns may repeat.
    bool has_full_eigenbasis = true;
};

/// Find complex eigenpairs using shifted QR for values and null spaces for vectors.
/// Repeated values share an eigenspace; defective matrices may return repeated vectors.
/// Throw std::runtime_error on nonconvergence or an unresolved eigenspace.
EigenResult eigendecomposition(const Mat& a, double tolerance = default_tolerance,
                              std::size_t max_iterations = 10000);

/// Compute only eigenvalues, avoiding eigenvector construction; complex values are supported.
/// Throw std::runtime_error if the QR iteration budget is exhausted.
ComplexVec eigenvalues(const Mat& a, double tolerance = default_tolerance,
                       std::size_t max_iterations = 10000);

/// Return only the eigenvector matrix from eigendecomposition, with vectors in columns.
ComplexMat eigenvectors(const Mat& a, double tolerance = default_tolerance,
                        std::size_t max_iterations = 10000);
}
