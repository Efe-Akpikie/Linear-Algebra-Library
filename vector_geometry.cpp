// Vector arithmetic and geometry; public contracts are in linalg/vector.hpp.

#include "include/linalg/vector.hpp"
#include "detail/validation.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace linalg {

// Add corresponding components of equal-length vectors.
Vec add(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    Vec result(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) result[i] = a[i] + b[i];
    return result;
}

// Subtract b from a component by component.
Vec subtract(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    Vec result(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) result[i] = a[i] - b[i];
    return result;
}

// Return a scaled copy so the input vector remains unchanged.
Vec scale(const Vec& v, double factor) {
    detail::vector(v); detail::scalar(factor);
    Vec result = v;
    for (auto& x : result) x *= factor;
    return result;
}

// Accumulate pairwise products into the scalar dot product.
double dot(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    // Use a wider accumulator to reduce rounding in the sum of products.
    long double result = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        result += static_cast<long double>(a[i]) * b[i];
    return static_cast<double>(result);
}

// Compute the right-handed 3D cross product a x b.
Vec cross(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    if (a.size() != 3) throw std::invalid_argument("cross product requires 3D vectors");
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

// Combine every component of a with every component of b to form a matrix.
Mat outer_product(const Vec& a, const Vec& b) {
    detail::vector(a); detail::vector(b);
    Mat result(a.size(), Vec(b.size()));
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j) result[i][j] = a[i] * b[j];
    return result;
}

// Compute Euclidean length using successive hypot calls rather than squaring entries.
double norm(const Vec& v) {
    detail::vector(v);
    double result = 0;
    for (double x : v) result = std::hypot(result, x);
    return result;
}

// Return a unit vector while keeping intermediate values in a safe numerical range.
Vec normalize(const Vec& v) {
    detail::vector(v);
    double largest = 0;
    for (double x : v) largest = std::max(largest, std::abs(x));
    if (largest == 0) throw std::domain_error("cannot normalize a zero vector");
    // First scale the largest component to one; this avoids squaring huge or tiny values.
    Vec result = v;
    for (auto& x : result) x /= largest;
    const double length = norm(result);
    for (auto& x : result) x /= length;
    return result;
}

// The distance between vectors is the length of their difference.
double distance(const Vec& a, const Vec& b) { return norm(subtract(a, b)); }

// Convert the dot product of unit directions to an angle in radians.
double angle_between(const Vec& a, const Vec& b) {
    detail::same_size(a, b);
    // Roundoff can put a cosine just outside [-1, 1], where acos would return NaN.
    return std::acos(std::clamp(dot(normalize(a), normalize(b)), -1.0, 1.0));
}

// Keep only the part of a pointing along the supplied direction.
Vec projection(const Vec& a, const Vec& onto) {
    detail::same_size(a, onto);
    // A unit direction avoids dividing by dot(onto, onto), which can overflow or underflow.
    const Vec unit = normalize(onto);
    return scale(unit, dot(a, unit));
}

// Remove the parallel component, leaving the perpendicular component of a.
Vec perp_projection(const Vec& a, const Vec& onto) { return subtract(a, projection(a, onto)); }

// Compare unit directions after aligning their signs, so antiparallel vectors count.
bool is_parallel(const Vec& a, const Vec& b, double tolerance) {
    detail::same_size(a, b); detail::tolerance(tolerance);
    const Vec ua = normalize(a), ub = normalize(b);
    const double sign = dot(ua, ub) < 0 ? -1.0 : 1.0;
    return norm(subtract(ua, scale(ub, sign))) <= tolerance;
}

// Test the normalized dot product; zero vectors are orthogonal by convention.
bool is_orthogonal(const Vec& a, const Vec& b, double tolerance) {
    detail::same_size(a, b); detail::tolerance(tolerance);
    if (norm(a) == 0 || norm(b) == 0) return true;
    return std::abs(dot(normalize(a), normalize(b))) <= tolerance;
}

// Accumulate one weighted contribution from each input row vector.
Vec linear_combination(const std::vector<Vec>& vectors, const Vec& weights) {
    detail::matrix(vectors); detail::vector(weights);
    if (vectors.size() != weights.size())
        throw std::invalid_argument("one weight is required per vector");
    Vec result(vectors.front().size(), 0);
    for (std::size_t i = 0; i < vectors.size(); ++i)
        for (std::size_t j = 0; j < result.size(); ++j) result[j] += weights[i] * vectors[i][j];
    return result;
}

// Apply the standard counterclockwise 2D rotation matrix to v.
Vec rotate(const Vec& v, double degrees) {
    detail::vector(v); detail::scalar(degrees);
    if (v.size() != 2) throw std::invalid_argument("rotation requires a 2D vector");
    // Reduce the angle before converting degrees to radians, preserving periodicity.
    const double rad = std::remainder(degrees, 360.0) * (std::acos(-1.0) / 180.0);
    return {v[0]*std::cos(rad) - v[1]*std::sin(rad), v[0]*std::sin(rad) + v[1]*std::cos(rad)};
}

// Apply both shear factors using the original coordinates.
Vec shear(const Vec& v, double shx, double shy) {
    detail::vector(v); detail::scalar(shx); detail::scalar(shy);
    if (v.size() != 2) throw std::invalid_argument("shearing requires a 2D vector");
    return {v[0] + shx*v[1], v[1] + shy*v[0]};
}

// Reflection about an axis keeps its parallel component and reverses the rest.
Vec reflection(const Vec& v, const Vec& axis) { return subtract(scale(projection(v, axis), 2), v); }

// Reflection across a hyperplane reverses only the component along its normal.
Vec reflect_across_normal(const Vec& v, const Vec& normal) {
    return subtract(v, scale(projection(v, normal), 2));
}
}
