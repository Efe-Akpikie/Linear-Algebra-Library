#pragma once
#include "types.hpp"

namespace linalg {
Vec add(const Vec& a, const Vec& b);
Vec subtract(const Vec& a, const Vec& b);
Vec scale(const Vec& v, double factor);
double dot(const Vec& a, const Vec& b);
Vec cross(const Vec& a, const Vec& b); // 3D only
Mat outer_product(const Vec& a, const Vec& b);
double norm(const Vec& v);
Vec normalize(const Vec& v);
double distance(const Vec& a, const Vec& b);
double angle_between(const Vec& a, const Vec& b); // radians, in [0, pi]
Vec projection(const Vec& a, const Vec& onto);
Vec perp_projection(const Vec& a, const Vec& onto);
bool is_parallel(const Vec& a, const Vec& b, double tolerance = default_tolerance);
bool is_orthogonal(const Vec& a, const Vec& b, double tolerance = default_tolerance);
// vectors[i] is multiplied by weights[i]. All vectors have equal dimensions.
Vec linear_combination(const std::vector<Vec>& vectors, const Vec& weights);
Vec rotate(const Vec& v, double degrees); // 2D only; counterclockwise
Vec shear(const Vec& v, double shx, double shy); // 2D only
Vec reflection(const Vec& v, const Vec& axis); // reflection about the axis
Vec reflect_across_normal(const Vec& v, const Vec& normal);
}
