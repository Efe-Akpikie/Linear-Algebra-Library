#include "include/linalg/vector.hpp"
#include "detail/validation.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace linalg {
Vec add(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    Vec result(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) result[i] = a[i] + b[i];
    return result;
}
Vec subtract(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    Vec result(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) result[i] = a[i] - b[i];
    return result;
}
Vec scale(const Vec& v, double factor) {
    detail::vector(v); detail::scalar(factor);
    Vec result = v;
    for (auto& x : result) x *= factor;
    return result;
}
double dot(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    long double result = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        result += static_cast<long double>(a[i]) * b[i];
    return static_cast<double>(result);
}
Vec cross(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    if (a.size() != 3) throw std::invalid_argument("cross product requires 3D vectors");
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}
Mat outer_product(const Vec& a, const Vec& b) {
    detail::vector(a); detail::vector(b);
    Mat result(a.size(), Vec(b.size()));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j) result[i][j] = a[i] * b[j];
    return result;
}
double norm(const Vec& v) {
    detail::vector(v);
    double result = 0;
    for (double x : v) result = std::hypot(result, x);
    return result;
}
Vec normalize(const Vec& v) {
    detail::vector(v);
    double largest = 0;
    for (double x : v) largest = std::max(largest, std::abs(x));
    if (largest == 0) throw std::domain_error("cannot normalize a zero vector");
    Vec result = v;
    for (auto& x : result) x /= largest;
    const double length = norm(result);
    for (auto& x : result) x /= length;
    return result;
}
double distance(const Vec& a, const Vec& b) { return norm(subtract(a, b)); }
double angle_between(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    return std::acos(std::clamp(dot(normalize(a), normalize(b)), -1.0, 1.0));
}
Vec projection(const Vec& a, const Vec& onto) {
    detail::same_size(a, onto);
    const Vec unit = normalize(onto);
    return scale(unit, dot(a, unit));
}
Vec perp_projection(const Vec& a, const Vec& onto) { return subtract(a, projection(a, onto)); }
bool is_parallel(const Vec& a, const Vec& b, double tolerance) {
    detail::same_size(a, b); detail::tolerance(tolerance);
    const Vec ua = normalize(a), ub = normalize(b);
    const double sign = dot(ua, ub) < 0 ? -1.0 : 1.0;
    return norm(subtract(ua, scale(ub, sign))) <= tolerance;
}
bool is_orthogonal(const Vec& a, const Vec& b, double tolerance) {
    detail::same_size(a, b); detail::tolerance(tolerance);
    if (norm(a) == 0 || norm(b) == 0) return true;
    return std::abs(dot(normalize(a), normalize(b))) <= tolerance;
}
Vec linear_combination(const std::vector<Vec>& vectors, const Vec& weights) {
    detail::matrix(vectors); detail::vector(weights);
    if (vectors.size() != weights.size())
        throw std::invalid_argument("one weight is required per vector");
    Vec result(vectors.front().size(), 0);
    for (std::size_t i = 0; i < vectors.size(); ++i)
        for (std::size_t j = 0; j < result.size(); ++j) result[j] += weights[i] * vectors[i][j];
    return result;
}
Vec rotate(const Vec& v, double degrees) {
    detail::vector(v); detail::scalar(degrees);
    if (v.size() != 2) throw std::invalid_argument("rotation requires a 2D vector");
    const double rad = std::remainder(degrees, 360.0) * (std::acos(-1.0) / 180.0);
    return {v[0]*std::cos(rad) - v[1]*std::sin(rad), v[0]*std::sin(rad) + v[1]*std::cos(rad)};
}
Vec shear(const Vec& v, double shx, double shy) {
    detail::vector(v); detail::scalar(shx); detail::scalar(shy);
    if (v.size() != 2) throw std::invalid_argument("shearing requires a 2D vector");
    return {v[0] + shx*v[1], v[1] + shy*v[0]};
}
Vec reflection(const Vec& v, const Vec& axis) { return subtract(scale(projection(v, axis), 2), v); }
Vec reflect_across_normal(const Vec& v, const Vec& normal) {
    return subtract(v, scale(projection(v, normal), 2));
}
}
