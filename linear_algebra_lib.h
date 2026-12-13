#pragma once
// Compatibility entry point. New code should include <linalg/linalg.hpp>
// and qualify functions with linalg::.
#include "include/linalg/linalg.hpp"

// Keep the original aliases and function names available without a namespace prefix.
// Their full contracts are documented in the corresponding include/linalg headers.
using linalg::Vec;
using linalg::Mat;
using linalg::print_matrix;
using linalg::dot;
using linalg::cross;
using linalg::norm;
using linalg::projection;
using linalg::reflection;
using linalg::gauss_jordan;
using linalg::ref;
using linalg::rref;
using linalg::determinant;
using linalg::rank;
using linalg::trace;
using linalg::multiply;
using linalg::transpose;
using linalg::distance;
using linalg::perp_projection;
using linalg::rotate;
using linalg::shear;
using linalg::scale;
using linalg::gram_schmidt;
using linalg::lu_decomposition;

/// Fill lower and upper so A = lower*upper, using the original unpivoted algorithm.
/// Throw std::domain_error when a diagonal pivot is unusable. For partial pivoting,
/// use linalg::lu_decomposition(A), which also returns the row permutation.
void lu_decomposition(const Mat& a, Mat& lower, Mat& upper);

/// Return real eigenvalues through the original API; non-real values throw std::domain_error.
/// Use linalg::eigenvalues(A) when complex eigenvalues should be returned instead.
Vec eigenvalues(const Mat& a);

/// Return the optimal nonnegative variables for max c^T*x subject to A*x <= b.
/// Throw std::domain_error on any nonoptimal status; linalg::simplex exposes those statuses.
Vec simplex_method(const Mat& a, const Vec& b, const Vec& c);
