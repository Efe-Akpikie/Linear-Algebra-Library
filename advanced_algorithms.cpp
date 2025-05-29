#include "linear_algebra_lib.h"
Mat gram_schmidt(const Mat &A) {
    int n = A.size(), m = A[0].size();
    Mat Q;
    for (int i = 0; i < n; ++i) {
        Vec v = A[i];
        for (const Vec &q : Q) {
            double proj_coeff = dot(v, q) / dot(q, q);
            for (size_t j = 0; j < v.size(); ++j) v[j] -= proj_coeff * q[j];
        }
        if (norm(v) > 1e-12) {
            for (double &x : v) x /= norm(v);
            Q.push_back(v);
        }
    }
    return Q;
}

Vec simplex_method(const Mat &A, const Vec &b, const Vec &c) {
    return {}; // Placeholder
}

Vec eigenvalues(const Mat &A) {
    return {}; // Placeholder
}
