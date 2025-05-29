#include "linear_algebra_lib.h"
Mat multiply(const Mat &A, const Mat &B) {
    int m = A.size(), n = B[0].size(), p = B.size();
    Mat C(m, Vec(n, 0));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < p; ++k)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

Mat transpose(const Mat &A) {
    int m = A.size(), n = A[0].size();
    Mat T(n, Vec(m));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            T[j][i] = A[i][j];
    return T;
}
