#pragma once
// Compatibility entry point. New code should include <linalg/linalg.hpp>
// and qualify functions with linalg::.
#include "include/linalg/linalg.hpp"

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

// Legacy overload: no permutation can be returned, so matrices requiring
// row swaps are rejected. Prefer linalg::lu_decomposition(A), returning P,L,U.
void lu_decomposition(const Mat& a, Mat& lower, Mat& upper);
// Legacy real-only return; throws for non-real eigenvalues.
Vec eigenvalues(const Mat& a);
// Legacy solution-only return; throws unless the optimum is finite and feasible.
Vec simplex_method(const Mat& a, const Vec& b, const Vec& c);
