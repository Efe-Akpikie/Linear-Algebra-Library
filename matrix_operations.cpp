// Dense matrix arithmetic, construction, integer powers, and formatted output.

#include "include/linalg/matrix.hpp"
#include "detail/validation.hpp"
#include <cstdint>
#include <iostream>

namespace linalg {

// Add matching entries of two same-shaped matrices.
Mat add(const Mat& a, const Mat& b) {
    detail::same_shape(a, b);
    Mat result = a;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < a[0].size(); ++j) result[i][j] += b[i][j];
    return result;
}

// Subtract matching entries of b from a.
Mat subtract(const Mat& a, const Mat& b) {
    detail::same_shape(a, b);
    Mat result = a;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < a[0].size(); ++j) result[i][j] -= b[i][j];
    return result;
}

// Multiply every entry of a copy by the requested scalar.
Mat scale(const Mat& a, double factor) {
    detail::matrix(a); detail::scalar(factor);
    Mat result = a;
    for (auto& row : result) for (auto& x : row) x *= factor;
    return result;
}

// Compute the matrix product C[i][j] = sum(a[i][k] * b[k][j]).
Mat multiply(const Mat& a, const Mat& b) {
    const auto inner = detail::matrix(a), columns = detail::matrix(b);
    if (inner != b.size()) throw std::invalid_argument("matrix multiplication dimensions do not match");
    Mat result(a.size(), Vec(columns, 0));
    // Visit an entire row of b and the output together for each a[i][k] multiplier.
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t k = 0; k < inner; ++k)
            for (std::size_t j = 0; j < columns; ++j) result[i][j] += a[i][k]*b[k][j];
    return result;
}

// Apply each matrix row to the column vector x to obtain one output component.
Vec multiply(const Mat& a, const Vec& x) {
    const auto columns = detail::matrix(a); detail::vector(x);
    if (columns != x.size()) throw std::invalid_argument("matrix/vector dimensions do not match");
    Vec result(a.size(), 0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < columns; ++j) result[i] += a[i][j]*x[j];
    return result;
}

// Construct a matrix whose rows are the original matrix's columns.
Mat transpose(const Mat& a) {
    const auto columns = detail::matrix(a);
    Mat result(columns, Vec(a.size()));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < columns; ++j) result[j][i] = a[i][j];
    return result;
}

// Allocate a rectangular matrix filled with zero.
Mat zeros(std::size_t rows, std::size_t columns) {
    if (rows == 0 || columns == 0) throw std::invalid_argument("matrix dimensions must be positive");
    return Mat(rows, Vec(columns, 0));
}

// Construct the square matrix that leaves vectors unchanged under multiplication.
Mat identity(std::size_t size) {
    Mat result = zeros(size, size);
    for (std::size_t i = 0; i < size; ++i) result[i][i] = 1;
    return result;
}

// Use exponentiation by squaring; negative exponents first invert the base matrix.
Mat power(const Mat& a, int exponent, double tolerance) {
    const auto n = detail::square(a); detail::tolerance(tolerance);
    Mat result = identity(n), base = exponent < 0 ? inverse(a, tolerance) : a;
    // Widen before negation so the most negative int exponent is handled safely.
    std::int64_t remaining = exponent;
    if (remaining < 0) remaining = -remaining;
    // Each binary digit of the exponent determines whether to include the current power.
    while (remaining > 0) {
        if (remaining % 2 != 0) result = multiply(result, base);
        remaining /= 2;
        if (remaining != 0) base = multiply(base, base);
    }
    return result;
}

// Sum the main diagonal of a square matrix.
double trace(const Mat& a) {
    const auto n = detail::square(a);
    double result = 0;
    for (std::size_t i = 0; i < n; ++i) result += a[i][i];
    return result;
}

// Write one matrix row per line to a caller-selected output stream.
void print_matrix(const Mat& a, std::ostream& out) {
    detail::matrix(a);
    for (const auto& row : a) {
        for (std::size_t j = 0; j < row.size(); ++j) out << (j ? " " : "") << row[j];
        out << '\n';
    }
}

// Convenience overload that prints to the console.
void print_matrix(const Mat& a) { print_matrix(a, std::cout); }
}
