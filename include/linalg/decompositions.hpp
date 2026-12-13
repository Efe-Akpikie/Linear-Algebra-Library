#pragma once
#include "types.hpp"

namespace linalg {
struct LUResult {
    Mat L, U;
    // Row i of P*A is row permutation[i] of A. Thus P*A = L*U.
    std::vector<std::size_t> permutation;
    int swaps = 0;
    double tolerance = default_tolerance;
    Vec solve(const Vec& b) const;
};
LUResult lu_decomposition(const Mat& a, double tolerance = default_tolerance);

// Input and output vectors are ROWS; dependent rows are omitted.
Mat gram_schmidt(const Mat& vectors, double tolerance = default_tolerance);
struct QRResult { Mat Q, R; }; // Full Q: m*m; R: m*n; A = Q*R
QRResult qr_decomposition(const Mat& a, double tolerance = default_tolerance);
Mat cholesky(const Mat& a, double tolerance = default_tolerance); // A = L*L^T

struct EigenResult {
    ComplexVec values;
    ComplexMat vectors; // vectors[row][column]; column j belongs to values[j]
    bool has_full_eigenbasis = true;
};
// General real square matrices, including complex eigenpairs.
// A defective matrix returns valid, possibly repeated vectors and sets the flag false.
EigenResult eigendecomposition(const Mat& a, double tolerance = default_tolerance,
                              std::size_t max_iterations = 10000);
ComplexVec eigenvalues(const Mat& a, double tolerance = default_tolerance,
                       std::size_t max_iterations = 10000);
ComplexMat eigenvectors(const Mat& a, double tolerance = default_tolerance,
                        std::size_t max_iterations = 10000);
}
