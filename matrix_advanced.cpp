#include "include/linalg/matrix.hpp"
#include "detail/validation.hpp"
#include <algorithm>
#include <utility>

namespace linalg::detail {
Reduction reduce(Mat a, std::size_t coefficient_columns, bool reduced, double t) {
    const auto columns = matrix(a); tolerance(t);
    double largest = 0;
    for (const auto& row : a)
        for (std::size_t j = 0; j < coefficient_columns; ++j)
            largest = std::max(largest, std::abs(row[j]));
    if (largest > 0) for (auto& row : a) for (auto& x : row) x /= largest;
    std::vector<std::size_t> pivots;
    std::size_t r = 0;
    for (std::size_t col = 0; col < coefficient_columns && r < a.size(); ++col) {
        std::size_t pivot = r;
        for (std::size_t i = r + 1; i < a.size(); ++i)
            if (std::abs(a[i][col]) > std::abs(a[pivot][col])) pivot = i;
        if (std::abs(a[pivot][col]) <= t) {
            for (std::size_t i = r; i < a.size(); ++i) a[i][col] = 0;
            continue;
        }
        std::swap(a[r], a[pivot]);
        const double divisor = a[r][col];
        for (std::size_t j = col; j < columns; ++j) a[r][j] /= divisor;
        a[r][col] = 1;
        for (std::size_t i = reduced ? 0 : r + 1; i < a.size(); ++i) {
            if (i == r) continue;
            const double factor = a[i][col];
            for (std::size_t j = col + 1; j < columns; ++j) a[i][j] -= factor*a[r][j];
            a[i][col] = 0;
        }
        pivots.push_back(col);
        ++r;
    }
    return {std::move(a), std::move(pivots)};
}
}
namespace linalg {
Mat ref(Mat a, double tolerance) {
    const auto columns = detail::matrix(a);
    return detail::reduce(std::move(a), columns, false, tolerance).matrix;
}
Mat rref(Mat a, double tolerance) {
    const auto columns = detail::matrix(a);
    return detail::reduce(std::move(a), columns, true, tolerance).matrix;
}
Mat gauss_jordan(Mat a, double tolerance) { return rref(std::move(a), tolerance); }
std::size_t rank(const Mat& a, double tolerance) {
    return detail::reduce(a, detail::matrix(a), false, tolerance).pivots.size();
}
std::vector<Vec> null_space(const Mat& a, double tolerance) {
    const auto n = detail::matrix(a);
    const auto reduction = detail::reduce(a, n, true, tolerance);
    std::vector<Vec> basis;
    std::size_t pivot_index = 0;
    for (std::size_t free = 0; free < n; ++free) {
        if (pivot_index < reduction.pivots.size() && reduction.pivots[pivot_index] == free) {
            ++pivot_index;
            continue;
        }
        Vec v(n, 0);
        v[free] = 1;
        for (std::size_t row = 0; row < reduction.pivots.size(); ++row)
            v[reduction.pivots[row]] = -reduction.matrix[row][free];
        basis.push_back(std::move(v));
    }
    return basis;
}
Mat inverse(const Mat& a, double tolerance) {
    const auto n = detail::square(a);
    Mat augmented = a;
    for (std::size_t i = 0; i < n; ++i) {
        augmented[i].resize(2*n, 0);
        augmented[i][n+i] = 1;
    }
    auto reduction = detail::reduce(std::move(augmented), n, true, tolerance);
    if (reduction.pivots.size() != n) throw std::domain_error("matrix is singular at the requested tolerance");
    Mat result(n, Vec(n));
    for (std::size_t i = 0; i < n; ++i)
        std::copy(reduction.matrix[i].begin() + n, reduction.matrix[i].end(), result[i].begin());
    return result;
}
namespace {
double cofactor_determinant(const Mat& a) {
    const auto n = a.size();
    if (n == 1) return a[0][0];
    if (n == 2) return a[0][0]*a[1][1] - a[0][1]*a[1][0];
    double result = 0;
    for (std::size_t col = 0; col < n; ++col) {
        if (a[0][col] == 0) continue;
        Mat minor(n-1, Vec(n-1));
        for (std::size_t i = 1; i < n; ++i) {
            std::size_t dst = 0;
            for (std::size_t j = 0; j < n; ++j) if (j != col) minor[i-1][dst++] = a[i][j];
        }
        result += (col % 2 ? -1 : 1)*a[0][col]*cofactor_determinant(minor);
    }
    return result;
}
}
double determinant(const Mat& a) { detail::square(a); return cofactor_determinant(a); }
}
