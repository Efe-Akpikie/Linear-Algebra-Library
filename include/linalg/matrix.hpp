#pragma once
#include "types.hpp"
#include <iosfwd>

namespace linalg {
// Matrices must be nonempty, rectangular, and finite. Shape errors throw
// std::invalid_argument. Inputs are preserved; returned matrices own their data.

/// Return A + B; both matrices must have the same shape.
Mat add(const Mat& a, const Mat& b);

/// Return A - B; both matrices must have the same shape.
Mat subtract(const Mat& a, const Mat& b);

/// Multiply every matrix entry by a finite scalar.
Mat scale(const Mat& a, double factor);

/// Multiply an m*k matrix by a k*n matrix, producing an m*n matrix.
Mat multiply(const Mat& a, const Mat& b);

/// Apply an m*n matrix to an n-component column vector, producing m components.
Vec multiply(const Mat& a, const Vec& x);

/// Exchange rows and columns: result[j][i] = a[i][j].
Mat transpose(const Mat& a);

/// Construct a zero-filled matrix; both dimensions must be positive.
Mat zeros(std::size_t rows, std::size_t columns);

/// Construct a positive-size square matrix with ones on its diagonal and zeros elsewhere.
Mat identity(std::size_t size);

/// Raise a square matrix to an integer power; zero returns identity.
/// Negative powers use the inverse and throw std::domain_error if it is singular.
Mat power(const Mat& a, int exponent, double tolerance = default_tolerance);

/// Return row echelon form, with unit pivots and zeros below each pivot.
Mat ref(Mat a, double tolerance = default_tolerance);

/// Return reduced row echelon form, with zeros above and below every unit pivot.
Mat rref(Mat a, double tolerance = default_tolerance);

/// Perform Gauss-Jordan elimination; this is another name for rref.
Mat gauss_jordan(Mat a, double tolerance = default_tolerance);

/// Invert a square matrix by reducing [A | I]; throw std::domain_error if singular.
Mat inverse(const Mat& a, double tolerance = default_tolerance);

/// Compute a square matrix's determinant by recursive cofactor expansion.
/// This educational algorithm has factorial cost; use it for small matrices.
double determinant(const Mat& a);

/// Count pivots after elimination, treating small pivots according to tolerance.
std::size_t rank(const Mat& a, double tolerance = default_tolerance);

/// Sum the diagonal entries of a square matrix.
double trace(const Mat& a);

/// Return a list of basis vectors satisfying A*x = 0, one vector per free variable.
/// Full column rank means only the zero solution exists, so the list is empty.
std::vector<Vec> null_space(const Mat& a, double tolerance = default_tolerance);

/// Write space-separated rows to the supplied stream, with one newline per row.
void print_matrix(const Mat& a, std::ostream& out);

/// Print the matrix to std::cout using the same row format as the stream overload.
void print_matrix(const Mat& a);
}
