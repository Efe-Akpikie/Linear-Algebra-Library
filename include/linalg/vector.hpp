#pragma once
#include "types.hpp"

namespace linalg {
// All vectors must be nonempty and finite. Operations on two vectors require
// matching dimensions unless stated otherwise. Invalid inputs throw
// std::invalid_argument; undefined geometric operations throw std::domain_error.

/// Return the component-wise sum a + b.
Vec add(const Vec& a, const Vec& b);

/// Return the component-wise difference a - b.
Vec subtract(const Vec& a, const Vec& b);

/// Multiply every component by a finite factor, leaving v unchanged.
Vec scale(const Vec& v, double factor);

/// Return the scalar dot product sum(a[i] * b[i]).
double dot(const Vec& a, const Vec& b);

/// Return the right-handed cross product; both vectors must have length three.
Vec cross(const Vec& a, const Vec& b);

/// Return the matrix a * b^T; a and b may have different lengths.
Mat outer_product(const Vec& a, const Vec& b);

/// Return the Euclidean length, computed with hypot to avoid unnecessary overflow.
double norm(const Vec& v);

/// Return a unit vector in v's direction; a zero vector has no direction and throws.
Vec normalize(const Vec& v);

/// Return the Euclidean distance between the endpoints of a and b.
double distance(const Vec& a, const Vec& b);

/// Return the angle in radians, in [0, pi]; both vectors must be nonzero.
double angle_between(const Vec& a, const Vec& b);

/// Return the component of a along the nonzero direction onto.
Vec projection(const Vec& a, const Vec& onto);

/// Return a - projection(a, onto), the component perpendicular to onto.
Vec perp_projection(const Vec& a, const Vec& onto);

/// Test whether nonzero vectors point along the same line, including opposite directions.
/// Tolerance bounds the distance between aligned unit directions.
bool is_parallel(const Vec& a, const Vec& b, double tolerance = default_tolerance);

/// Test whether the absolute dot product of unit directions is within tolerance.
/// A zero vector is considered orthogonal to every vector.
bool is_orthogonal(const Vec& a, const Vec& b, double tolerance = default_tolerance);

/// Return sum(weights[i] * vectors[i]); provide one weight per equal-length row vector.
Vec linear_combination(const std::vector<Vec>& vectors, const Vec& weights);

/// Rotate a 2D vector counterclockwise by an angle measured in degrees.
Vec rotate(const Vec& v, double degrees);

/// Shear a 2D vector: {x + shx*y, y + shy*x}, using the original x and y.
Vec shear(const Vec& v, double shx, double shy);

/// Reflect v about the line through the origin along the nonzero axis.
Vec reflection(const Vec& v, const Vec& axis);

/// Reflect v across the hyperplane through the origin perpendicular to normal.
/// In 2D this hyperplane is a line; in 3D it is a plane. The normal must be nonzero.
Vec reflect_across_normal(const Vec& v, const Vec& normal);
}
