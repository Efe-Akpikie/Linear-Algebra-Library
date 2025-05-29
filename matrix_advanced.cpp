// matrix_advanced.cpp
#include "linear_algebra_lib.h"

Mat ref(Mat A) {
    int lead = 0;
    int rowCount = A.size();
    int colCount = A[0].size();
    for (int r = 0; r < rowCount; ++r) {
        if (lead >= colCount) break;
        int i = r;
        while (fabs(A[i][lead]) < 1e-12) {
            if (++i == rowCount) {
                i = r;
                if (++lead == colCount) return A;
            }
        }
        swap(A[i], A[r]);
        double lv = A[r][lead];
        for (int j = 0; j < colCount; ++j) A[r][j] /= lv;
        for (int i = r + 1; i < rowCount; ++i) {
            double factor = A[i][lead];
            for (int j = 0; j < colCount; ++j) A[i][j] -= factor * A[r][j];
        }
        ++lead;
    }
    return A;
}

Mat rref(Mat A) {
    A = ref(A);
    int m = A.size(), n = A[0].size();
    for (int i = m - 1; i >= 0; --i) {
        int lead = -1;
        for (int j = 0; j < n; ++j) {
            if (fabs(A[i][j]) > 1e-12) {
                lead = j;
                break;
            }
        }
        if (lead != -1) {
            for (int k = 0; k < i; ++k) {
                double factor = A[k][lead];
                for (int j = 0; j < n; ++j) A[k][j] -= factor * A[i][j];
            }
        }
    }
    return A;
}

double determinant(Mat A) {
    int n = A.size();
    if (n == 1) return A[0][0];
    if (n == 2) return A[0][0]*A[1][1] - A[0][1]*A[1][0];
    double det = 0.0;
    for (int p = 0; p < n; ++p) {
        Mat submatrix(n - 1, Vec(n - 1));
        for (int i = 1; i < n; ++i) {
            int colIndex = 0;
            for (int j = 0; j < n; ++j) {
                if (j == p) continue;
                submatrix[i - 1][colIndex++] = A[i][j];
            }
        }
        det += A[0][p] * determinant(submatrix) * (p % 2 == 0 ? 1 : -1);
    }
    return det;
}

double trace(const Mat &A) {
    double sum = 0.0;
    for (size_t i = 0; i < A.size(); ++i) sum += A[i][i];
    return sum;
}

int rank(Mat A) {
    A = rref(A);
    int rank = 0;
    for (auto &row : A) {
        for (double val : row) {
            if (fabs(val) > 1e-12) {
                ++rank;
                break;
            }
        }
    }
    return rank;
}

void lu_decomposition(const Mat &A, Mat &L, Mat &U) {
    int n = A.size();
    L = Mat(n, Vec(n, 0));
    U = Mat(n, Vec(n, 0));
    for (int i = 0; i < n; ++i) {
        for (int k = i; k < n; ++k) {
            double sum = 0.0;
            for (int j = 0; j < i; ++j) sum += L[i][j] * U[j][k];
            U[i][k] = A[i][k] - sum;
        }
        for (int k = i; k < n; ++k) {
            if (i == k) L[i][i] = 1;
            else {
                double sum = 0.0;
                for (int j = 0; j < i; ++j) sum += L[k][j] * U[j][i];
                L[k][i] = (A[k][i] - sum) / U[i][i];
            }
        }
    }
}
