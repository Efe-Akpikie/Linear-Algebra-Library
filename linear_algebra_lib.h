#ifndef LINEAR_ALGEBRA_LIB_H
#define LINEAR_ALGEBRA_LIB_H
#include <vector>
#include <iostream>
#include <cmath>
using namespace std;
typedef vector<double> Vec;
typedef vector<Vec> Mat;
void print_matrix(const Mat &A);
double dot(const Vec &a, const Vec &b);
Vec cross(const Vec &a, const Vec &b);
double norm(const Vec &v);
Vec projection(const Vec &a, const Vec &b);
Vec reflection(const Vec &v, const Vec &n);
Mat gauss_jordan(Mat A);
Mat ref(Mat A);
Mat rref(Mat A);
double determinant(Mat A);
int rank(Mat A);
double trace(const Mat &A);
void lu_decomposition(const Mat &A, Mat &L, Mat &U);
Mat multiply(const Mat &A, const Mat &B);
Mat transpose(const Mat &A);
double distance(const Vec &a, const Vec &b);
Vec perp_projection(const Vec &a, const Vec &b);
Vec rotate(const Vec &v, double angle);
Vec shear(const Vec &v, double shx, double shy);
Vec scale(const Vec &v, double factor);
Mat gram_schmidt(const Mat &A);
Vec simplex_method(const Mat &A, const Vec &b, const Vec &c);
Vec eigenvalues(const Mat &A);
#endif