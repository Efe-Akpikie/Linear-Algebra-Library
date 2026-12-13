#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace linalg {
using Vec = std::vector<double>;
using Mat = std::vector<Vec>;
using Complex = std::complex<double>;
using ComplexVec = std::vector<Complex>;
using ComplexMat = std::vector<ComplexVec>;

// Relative tolerance unless an operation documents an absolute geometric test.
inline constexpr double default_tolerance = 1e-12;
}
