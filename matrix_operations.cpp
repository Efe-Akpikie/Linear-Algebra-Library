#include "include/linalg/matrix.hpp"
#include "detail/validation.hpp"
#include <cstdint>
#include <iostream>

namespace linalg {
Mat add(const Mat& a, const Mat& b) {
    detail::same_shape(a, b);
    Mat result = a;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < a[0].size(); ++j) result[i][j] += b[i][j];
    return result;
}
Mat subtract(const Mat& a, const Mat& b) {
    detail::same_shape(a, b);
    Mat result = a;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < a[0].size(); ++j) result[i][j] -= b[i][j];
    return result;
}
Mat scale(const Mat& a, double factor) {
    detail::matrix(a); detail::scalar(factor);
    Mat result = a;
    for (auto& row : result) for (auto& x : row) x *= factor;
    return result;
}
Mat multiply(const Mat& a, const Mat& b) {
    const auto inner = detail::matrix(a), columns = detail::matrix(b);
    if (inner != b.size()) throw std::invalid_argument("matrix multiplication dimensions do not match");
    Mat result(a.size(), Vec(columns, 0));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t k = 0; k < inner; ++k)
            for (std::size_t j = 0; j < columns; ++j) result[i][j] += a[i][k]*b[k][j];
    return result;
}
Vec multiply(const Mat& a, const Vec& x) {
    const auto columns = detail::matrix(a); detail::vector(x);
    if (columns != x.size()) throw std::invalid_argument("matrix/vector dimensions do not match");
    Vec result(a.size(), 0);
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < columns; ++j) result[i] += a[i][j]*x[j];
    return result;
}
Mat transpose(const Mat& a) {
    const auto columns = detail::matrix(a);
    Mat result(columns, Vec(a.size()));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < columns; ++j) result[j][i] = a[i][j];
    return result;
}
Mat zeros(std::size_t rows, std::size_t columns) {
    if (rows == 0 || columns == 0) throw std::invalid_argument("matrix dimensions must be positive");
    return Mat(rows, Vec(columns, 0));
}
Mat identity(std::size_t size) {
    Mat result = zeros(size, size);
    for (std::size_t i = 0; i < size; ++i) result[i][i] = 1;
    return result;
}
Mat power(const Mat& a, int exponent, double tolerance) {
    const auto n = detail::square(a); detail::tolerance(tolerance);
    Mat result = identity(n), base = exponent < 0 ? inverse(a, tolerance) : a;
    std::int64_t remaining = exponent;
    if (remaining < 0) remaining = -remaining;
    while (remaining > 0) {
        if (remaining % 2 != 0) result = multiply(result, base);
        remaining /= 2;
        if (remaining != 0) base = multiply(base, base);
    }
    return result;
}
double trace(const Mat& a) {
    const auto n = detail::square(a);
    double result = 0;
    for (std::size_t i = 0; i < n; ++i) result += a[i][i];
    return result;
}
void print_matrix(const Mat& a, std::ostream& out) {
    detail::matrix(a);
    for (const auto& row : a) {
        for (std::size_t j = 0; j < row.size(); ++j) out << (j ? " " : "") << row[j];
        out << '\n';
    }
}
void print_matrix(const Mat& a) { print_matrix(a, std::cout); }
}
