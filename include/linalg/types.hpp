#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace linalg {
/// A dense real vector; its length is its dimension.
using Vec = std::vector<double>;
/// A dense real matrix stored as rows: matrix[row][column].
using Mat = std::vector<Vec>;
/// A complex number, used when a real matrix has non-real eigenpairs.
using Complex = std::complex<double>;
/// A vector of complex numbers, such as a list of eigenvalues.
using ComplexVec = std::vector<Complex>;
/// A complex matrix; eigenvectors are stored in its columns.
using ComplexMat = std::vector<ComplexVec>;

// Relative tolerance unless an operation documents an absolute geometric test.
inline constexpr double default_tolerance = 1e-12;
}
