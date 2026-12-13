#pragma once
#include "types.hpp"
#include <iosfwd>

namespace linalg {
Mat add(const Mat& a, const Mat& b);
Mat subtract(const Mat& a, const Mat& b);
Mat scale(const Mat& a, double factor);
Mat multiply(const Mat& a, const Mat& b);
Vec multiply(const Mat& a, const Vec& x);
Mat transpose(const Mat& a);
Mat zeros(std::size_t rows, std::size_t columns);
Mat identity(std::size_t size);
Mat power(const Mat& a, int exponent, double tolerance = default_tolerance);
Mat ref(Mat a, double tolerance = default_tolerance);
Mat rref(Mat a, double tolerance = default_tolerance);
Mat gauss_jordan(Mat a, double tolerance = default_tolerance);
Mat inverse(const Mat& a, double tolerance = default_tolerance);
double determinant(const Mat& a); // recursive cofactor expansion
std::size_t rank(const Mat& a, double tolerance = default_tolerance);
double trace(const Mat& a);
// Each returned vector is a basis vector; full column rank returns an empty list.
std::vector<Vec> null_space(const Mat& a, double tolerance = default_tolerance);
void print_matrix(const Mat& a, std::ostream& out);
void print_matrix(const Mat& a);
}
