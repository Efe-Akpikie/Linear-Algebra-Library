// linear_algebra_lib.cpp
#include "linear_algebra_lib.h"

void print_matrix(const Mat &A) {
    for (const auto &row : A) {
        for (double val : row) cout << val << " ";
        cout << "\n";
    }
    cout << endl;
}

double dot(const Vec &a, const Vec &b) {
    double res = 0;
    for (size_t i = 0; i < a.size(); ++i) res += a[i] * b[i];
    return res;
}

Vec cross(const Vec &a, const Vec &b) {
    return {a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0]};
}

double norm(const Vec &v) {
    return sqrt(dot(v, v));
}

Vec projection(const Vec &a, const Vec &b) {
    double scale = dot(a, b) / dot(b, b);
    Vec result(b.size());
    for (size_t i = 0; i < b.size(); ++i) result[i] = b[i] * scale;
    return result;
}

Vec reflection(const Vec &v, const Vec &n) {
    Vec proj = projection(v, n);
    Vec res(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        res[i] = 2 * proj[i] - v[i];
    return res;
}

Mat gauss_jordan(Mat A) {
    int m = A.size(), n = A[0].size();
    int lead = 0;
    for (int r = 0; r < m; ++r) {
        if (lead >= n) return A;
        int i = r;
        while (fabs(A[i][lead]) < 1e-12) {
            i++;
            if (i == m) {
                i = r;
                lead++;
                if (lead == n) return A;
            }
        }
        swap(A[i], A[r]);
        double lv = A[r][lead];
        for (int j = 0; j < n; ++j) A[r][j] /= lv;
        for (int i = 0; i < m; ++i) {
            if (i != r) {
                double lv = A[i][lead];
                for (int j = 0; j < n; ++j) A[i][j] -= lv * A[r][j];
            }
        }
        lead++;
    }
    return A;
}
