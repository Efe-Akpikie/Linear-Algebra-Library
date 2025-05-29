#define _USE_MATH_DEFINES
#include <cmath>
#include "linear_algebra_lib.h"

#include <cassert>
double distance(const Vec &a, const Vec &b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) sum += pow(a[i] - b[i], 2);
    return sqrt(sum);
}

Vec perp_projection(const Vec &a, const Vec &b) {
    Vec proj = projection(a, b);
    Vec perp(a.size());
    for (size_t i = 0; i < a.size(); ++i) perp[i] = a[i] - proj[i];
    return perp;
}

Vec rotate(const Vec &v, double angle) {
    assert(v.size() == 2);
    double rad = angle * M_PI / 180.0;
    return {
        v[0] * cos(rad) - v[1] * sin(rad),
        v[0] * sin(rad) + v[1] * cos(rad)
    };
}

Vec shear(const Vec &v, double shx, double shy) {
    assert(v.size() == 2);
    return {
        v[0] + shx * v[1],
        v[1] + shy * v[0]
    };
}

Vec scale(const Vec &v, double factor) {
    Vec res(v.size());
    for (size_t i = 0; i < v.size(); ++i) res[i] = v[i] * factor;
    return res;
}
