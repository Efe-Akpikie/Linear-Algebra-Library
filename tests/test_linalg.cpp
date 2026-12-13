// Dependency-free checks of numerical identities, documented conventions, and error paths.

#include <linalg/linalg.hpp>
#include "../linear_algebra_lib.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace la = linalg;
namespace {
std::size_t checks = 0;

// Count a test condition and stop the suite with a descriptive error on failure.
void check(bool condition, const std::string& message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

// Compare scalars with a relative tolerance and an absolute floor near zero.
bool near(double a, double b, double tolerance = 1e-9) {
    return std::abs(a-b) <= tolerance*std::max({1.0, std::abs(a), std::abs(b)});
}

// Require equal vector lengths and approximate equality of every component.
bool near(const la::Vec& a, const la::Vec& b, double tolerance = 1e-9) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (!near(a[i], b[i], tolerance)) return false;
    return true;
}

// Require equal matrix shapes and approximate equality of corresponding rows.
bool near(const la::Mat& a, const la::Mat& b, double tolerance = 1e-9) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (!near(a[i], b[i], tolerance)) return false;
    return true;
}

// Verify that an operation throws the expected exception type; other exceptions propagate.
template<class Error = std::invalid_argument, class F>
void throws(F action, const std::string& message) {
    bool caught = false;
    try { action(); } catch (const Error&) { caught = true; }
    check(caught, message);
}

// Exercise vector arithmetic, geometry, unit conventions, and invalid inputs.
void vectors() {
    const la::Vec a{1, 2, 3}, b{4, 5, 6};
    check(near(la::add(a, b), la::Vec{5, 7, 9}), "vector addition");
    check(near(la::subtract(b, a), la::Vec{3, 3, 3}), "vector subtraction");
    check(near(la::scale(a, 2), la::Vec{2, 4, 6}), "vector scaling");
    check(near(la::dot(a, b), 32), "dot product");
    check(near(la::cross(a, b), la::Vec{-3, 6, -3}), "cross product");
    check(near(la::outer_product({1, 2}, {3, 4, 5}), la::Mat{{3, 4, 5}, {6, 8, 10}}), "outer product");
    check(near(la::norm({3, 4}), 5), "norm");
    check(near(la::normalize({3, 4}), la::Vec{0.6, 0.8}), "normalization regression");
    check(near(la::normalize({3e300, 4e300}), la::Vec{0.6, 0.8}), "large vector normalization");
    check(near(la::normalize({3e-300, 4e-300}), la::Vec{0.6, 0.8}), "small vector normalization");
    check(near(la::distance(a, b), std::sqrt(27.0)), "distance");
    check(near(la::angle_between({1, 0}, {0, 1}), std::acos(-1.0)/2), "angle radians");
    check(near(la::projection({3, 4}, {2, 0}), la::Vec{3, 0}), "projection");
    check(near(la::perp_projection({3, 4}, {2, 0}), la::Vec{0, 4}), "perpendicular projection");
    check(la::is_parallel(a, la::scale(a, -2)), "antiparallel vectors");
    check(!la::is_parallel({1, 0}, {1, 1}), "nonparallel vectors");
    check(la::is_orthogonal({1, 0}, {0, 1}), "orthogonal vectors");
    check(la::is_orthogonal({0, 0}, {1, 2}), "zero is orthogonal");
    check(near(la::linear_combination({{1, 2}, {3, 4}}, {2, -1}), la::Vec{-1, 0}), "linear combination");
    check(near(la::rotate({1, 0}, 90), la::Vec{0, 1}), "rotation degrees");
    check(near(la::shear({2, 3}, 2, -1), la::Vec{8, 1}), "shearing");
    check(near(la::reflection({3, 4}, {1, 0}), la::Vec{3, -4}), "reflection about axis");
    check(near(la::reflect_across_normal({3, 4}, {1, 0}), la::Vec{-3, 4}), "reflection across normal");
    throws([&] { la::dot(a, {1}); }, "dimension validation");
    throws([] { la::cross({1, 2}, {3, 4}); }, "cross dimension validation");
    throws([] { la::rotate({1, 2, 3}, 20); }, "rotation dimension validation");
    throws([] { la::shear({1}, 1, 1); }, "shear dimension validation");
    throws([] { la::norm({}); }, "empty vector validation");
    throws<std::domain_error>([] { la::normalize({0, 0}); }, "zero normalization");
    throws<std::domain_error>([] { la::projection({1, 2}, {0, 0}); }, "zero projection");
    throws<std::domain_error>([] { la::is_parallel({0, 0}, {1, 0}); }, "undefined zero direction");
    throws([] { la::linear_combination({{1}, {2}}, {1}); }, "weights validation");
    throws([] { la::dot({std::numeric_limits<double>::infinity()}, {1}); }, "finite entries");
    throws([] { la::is_parallel({1}, {1}, 0); }, "positive tolerance validation");
}

// Check matrix arithmetic, row reduction, inverses, null spaces, and shape validation.
void matrices() {
    const la::Mat a{{1, 2}, {3, 4}}, b{{2, 0}, {1, 2}};
    check(near(la::add(a, b), la::Mat{{3, 2}, {4, 6}}), "matrix addition");
    check(near(la::subtract(a, b), la::Mat{{-1, 2}, {2, 2}}), "matrix subtraction");
    check(near(la::scale(a, 2), la::Mat{{2, 4}, {6, 8}}), "matrix scaling");
    check(near(la::multiply(a, b), la::Mat{{4, 4}, {10, 8}}), "matrix multiplication");
    check(near(la::multiply(a, la::Vec{2, 3}), la::Vec{8, 18}), "matrix vector multiplication");
    check(near(la::transpose({{1, 2, 3}, {4, 5, 6}}), la::Mat{{1, 4}, {2, 5}, {3, 6}}), "rectangular transpose");
    check(near(la::zeros(2, 3), la::Mat{{0, 0, 0}, {0, 0, 0}}), "zeros");
    check(near(la::power(a, 0), la::identity(2)), "zero power");
    check(near(la::power(a, 3), la::multiply(la::multiply(a, a), a)), "positive power");
    check(near(la::power(a, -2), la::multiply(la::inverse(a), la::inverse(a))), "negative power");
    check(near(la::power(la::identity(1), std::numeric_limits<int>::min()), la::identity(1)), "INT_MIN exponent");
    check(near(la::multiply(a, la::inverse(a)), la::identity(2)), "inverse residual");
    check(near(la::determinant({{6}}), 6), "1D determinant");
    check(near(la::determinant(a), -2), "2D determinant");
    check(near(la::determinant({{6, 1, 1}, {4, -2, 5}, {2, 8, 7}}), -306), "recursive determinant");
    check(near(la::trace(a), 5), "trace");
    const la::Mat dependent{{0, 2, 4}, {0, 1, 2}, {0, 0, 0}};
    check(la::rank(dependent) == 1, "rank of dependent rows");
    check(near(la::rref(dependent), la::Mat{{0, 1, 2}, {0, 0, 0}, {0, 0, 0}}), "RREF skips zero column");
    check(near(la::ref({{0, 1}, {2, 3}}), la::Mat{{1, 1.5}, {0, 1}}), "REF pivots");
    check(near(la::gauss_jordan(a), la::rref(a)), "Gauss Jordan alias");
    const auto basis = la::null_space(dependent);
    check(basis.size() == 2, "nullity");
    for (const auto& v : basis) check(near(la::multiply(dependent, v), la::Vec(3, 0)), "nullspace residual");
    check(la::null_space(a).empty(), "trivial nullspace");
    check(la::null_space(la::zeros(2, 3)).size() == 3, "zero matrix nullspace");
    check(la::rank(la::scale(a, 1e-100)) == 2, "rank scaling");
    check(near(la::multiply(la::scale(a, 1e-100), la::inverse(la::scale(a, 1e-100))), la::identity(2)), "inverse scaling");
    std::ostringstream text;
    la::print_matrix(a, text);
    check(text.str() == "1 2\n3 4\n", "matrix formatting");
    throws([] { la::transpose({}); }, "empty matrix validation");
    throws([] { la::transpose({{1, 2}, {3}}); }, "ragged matrix validation");
    throws([] { la::trace({{1, 2}}); }, "square validation");
    throws([] { la::zeros(0, 2); }, "positive dimensions");
    throws([&] { la::multiply(a, la::Vec{1}); }, "matrix vector dimension validation");
    throws([&] { la::multiply(a, la::Mat{{1, 2}}); }, "matrix product dimension validation");
    throws([&] { la::add(a, la::Mat{{1, 2}}); }, "matrix addition dimension validation");
    throws<std::domain_error>([] { la::inverse({{1, 2}, {2, 4}}); }, "singular inverse");
}

// Check solution classifications and mathematical identities for LU, QR, and Cholesky.
void systems_and_decompositions() {
    const la::Mat a{{2, 1, -1}, {-3, -1, 2}, {-2, 1, 2}};
    const la::Vec b{8, -11, -3};
    const auto solution = la::solve(a, b);
    check(solution.status == la::SolutionStatus::unique, "unique solution status");
    check(near(solution.particular, la::Vec{2, 3, -1}), "unique solution");
    const la::Mat under{{1, 2, 3}, {2, 4, 6}};
    const auto infinite = la::solve(under, {4, 8});
    check(infinite.status == la::SolutionStatus::infinite && infinite.null_basis.size() == 2, "infinite status");
    check(near(la::multiply(under, infinite.particular), la::Vec{4, 8}), "particular solution");
    for (const auto& v : infinite.null_basis)
        check(near(la::multiply(under, la::add(infinite.particular, la::scale(v, 3))), la::Vec{4, 8}), "general solution");
    check(la::solve(under, {4, 9}).status == la::SolutionStatus::inconsistent, "inconsistent status");
    check(la::solve({{0, 0}}, {0}).null_basis.size() == 2, "all zero system");
    check(la::solve({{0, 0}}, {1e-20}).status == la::SolutionStatus::inconsistent, "zero coefficients nonzero RHS");
    check(near(la::solve(la::scale(a, 1e-100), la::scale(b, 1e-100)).particular, solution.particular), "system scaling");
    const auto lu = la::lu_decomposition(a);
    la::Mat permuted;
    for (auto row : lu.permutation) permuted.push_back(a[row]);
    check(near(la::multiply(lu.L, lu.U), permuted), "pivoted LU reconstruction");
    check(near(lu.solve(b), solution.particular), "LU solve");
    check(near(lu.solve(la::multiply(a, la::Vec{1, -1, 2})), la::Vec{1, -1, 2}), "reused LU solve");
    check(near(la::forward_substitution({{2, 0}, {3, 1}}, {4, 8}), la::Vec{2, 2}), "forward substitution");
    check(near(la::back_substitution({{2, 3}, {0, 1}}, {8, 2}), la::Vec{1, 2}), "back substitution");
    const auto orthogonal = la::gram_schmidt({{3, 4, 0}, {6, 8, 0}, {1, 0, 1}, {0, 0, 0}});
    check(orthogonal.size() == 2, "Gram Schmidt drops dependent and zero rows");
    check(near(la::multiply(orthogonal, la::transpose(orthogonal)), la::identity(2)), "Gram Schmidt orthonormality");
    check(near(orthogonal[0], la::Vec{0.6, 0.8, 0}), "Gram Schmidt normalization regression");
    check(la::gram_schmidt(la::zeros(2, 3)).empty(), "zero span");
    for (const auto& input : std::vector<la::Mat>{a, {{1, 2}, {3, 4}, {5, 6}}, {{1, 2, 3}, {4, 5, 6}}, la::zeros(3, 2), {{1, 2}, {2, 4}}, {{2}}}) {
        const auto qr = la::qr_decomposition(input);
        check(near(la::multiply(qr.Q, qr.R), input), "QR reconstruction");
        check(near(la::multiply(la::transpose(qr.Q), qr.Q), la::identity(input.size())), "QR orthogonality");
    }
    const la::Mat design{{1, 0}, {1, 1}, {1, 2}};
    const la::Vec rhs{1, 2, 2};
    const auto fit = la::least_squares(design, rhs);
    check(near(fit, la::Vec{7.0/6, 0.5}), "least squares line");
    const auto residual = la::subtract(la::multiply(design, fit), rhs);
    check(near(la::multiply(la::transpose(design), residual), la::Vec{0, 0}), "least squares residual orthogonality");
    const la::Mat spd{{4, 12, -16}, {12, 37, -43}, {-16, -43, 98}};
    const auto lower = la::cholesky(spd);
    check(near(lower, la::Mat{{2, 0, 0}, {6, 1, 0}, {-8, 5, 3}}), "Cholesky known factors");
    check(near(la::multiply(lower, la::transpose(lower)), spd), "Cholesky reconstruction");
    throws([] { la::solve({{1}}, {1, 2}); }, "solve dimensions");
    throws<std::domain_error>([] { la::lu_decomposition({{0, 1}, {0, 2}}); }, "singular LU");
    throws([] { la::back_substitution({{1, 0}, {1, 1}}, {1, 2}); }, "triangular validation");
    throws<std::domain_error>([] { la::least_squares({{1, 2}, {2, 4}}, {1, 2}); }, "rank deficient least squares");
    throws([] { la::least_squares({{1, 2}}, {1}); }, "underdetermined least squares");
    throws<std::domain_error>([] { la::cholesky({{1, 2}, {0, 1}}); }, "nonsymmetric Cholesky");
    throws<std::domain_error>([] { la::cholesky({{1, 2}, {2, 1}}); }, "indefinite Cholesky");
    throws<std::domain_error>([] { la::cholesky({{1, 1}, {1, 1}}); }, "semidefinite Cholesky");
}

// Verify A*v approximately equals lambda*v for every returned unit eigenvector.
// Also check eigenvalue trace and whether a full independent eigenbasis is expected.
void eigen_residuals(const la::Mat& a, bool full = true) {
    const auto eigen = la::eigendecomposition(a);
    const auto n = a.size();
    check(eigen.values.size() == n && eigen.vectors.size() == n, "eigen result dimensions");
    check(eigen.has_full_eigenbasis == full, "eigenbasis flag");
    la::Complex sum = 0;
    double magnitude = 0;
    for (const auto& row : a) for (double x : row) magnitude = std::max(magnitude, std::abs(x));
    for (std::size_t j = 0; j < n; ++j) {
        sum += eigen.values[j];
        double residual = 0, length = 0;
        for (std::size_t i = 0; i < n; ++i) {
            la::Complex value = 0;
            for (std::size_t k = 0; k < n; ++k) value += a[i][k]*eigen.vectors[k][j];
            residual = std::hypot(residual, std::abs(value-eigen.values[j]*eigen.vectors[i][j]));
            length = std::hypot(length, std::abs(eigen.vectors[i][j]));
        }
        check(near(length, 1), "unit eigenvector");
        check(residual <= 1e-7*std::max(magnitude, 1e-200), "eigenpair residual");
    }
    check(std::abs(sum-la::trace(a)) <= 1e-7*std::max(magnitude, 1e-200), "sum of eigenvalues equals trace");
}

// Cover real, complex, repeated, defective, and zero eigenvalue cases.
void eigen_cases() {
    eigen_residuals({{5}});
    eigen_residuals(la::zeros(3, 3));
    eigen_residuals(la::identity(4));
    eigen_residuals({{2, 1}, {1, 2}});
    eigen_residuals({{0, -1}, {1, 0}});
    eigen_residuals({{2, 1}, {0, 2}}, false);
    eigen_residuals({{0, 1, 0}, {0, 0, 1}, {0, 0, 0}}, false);
    eigen_residuals({{0, 0, 1}, {1, 0, 0}, {0, 1, 0}});
    eigen_residuals({{4, 2, 1}, {0, 3, 1}, {0, 0, -1}});
    eigen_residuals({{2, 0, 1}, {0, 2, 1}, {0, 0, 3}}); // Repeated, nondefective eigenvalue.
    eigen_residuals(la::scale(la::Mat{{0, -1}, {1, 0}}, 1e-100));
    const auto values = la::eigenvalues({{0, -1}, {1, 0}});
    check(near(std::abs(values[0].imag()), 1) && near(values[0].real(), 0), "complex eigenvalues");
    check(la::eigenvectors({{1}}).size() == 1, "eigenvectors convenience API");
    throws([] { la::eigenvalues({{1, 2}}); }, "eigen square validation");
    throws<std::runtime_error>([] { la::eigenvalues({{0, -1}, {1, 0}}, 1e-12, 0); }, "eigen convergence limit");
}

// Check optimal, infeasible, unbounded, degenerate, and iteration-limited simplex outcomes.
void linear_programming() {
    const auto lp = la::simplex({{1, 1}, {1, 0}, {0, 1}}, {4, 2, 3}, {3, 2});
    check(lp.status == la::SimplexStatus::optimal, "simplex optimal status");
    check(near(lp.solution, la::Vec{2, 2}) && near(lp.objective, 10), "simplex optimum");
    const auto phase_one = la::simplex({{-1}, {1}}, {-1, 3}, {1});
    check(phase_one.status == la::SimplexStatus::optimal && near(phase_one.solution, la::Vec{3}), "two phase simplex");
    check(la::simplex({{1}, {-1}}, {1, -2}, {1}).status == la::SimplexStatus::infeasible, "infeasible LP");
    check(la::simplex({{0}}, {-1}, {1}).status == la::SimplexStatus::infeasible, "impossible zero constraint");
    check(la::simplex({{-1}}, {-1}, {1}).status == la::SimplexStatus::unbounded, "unbounded LP after phase one");
    check(la::simplex({}, {}, {1}).status == la::SimplexStatus::unbounded, "unconstrained positive objective");
    check(la::simplex({}, {}, {-1}).status == la::SimplexStatus::optimal, "unconstrained negative objective");
    check(la::simplex({{1}}, {0}, {1}).status == la::SimplexStatus::optimal, "degenerate LP");
    check(la::simplex({{1}}, {3}, {1}, 1e-12, 0).status == la::SimplexStatus::iteration_limit, "simplex iteration limit");
    const auto equality = la::simplex({{1}, {-1}, {-2}}, {2, -2, -4}, {-1});
    check(equality.status == la::SimplexStatus::optimal && near(equality.objective, -2), "redundant negative bounds");
    const auto cycling = la::simplex({{0.5, -5.5, -2.5, 9}, {0.5, -1.5, -0.5, 1}, {1, 0, 0, 0}},
                                    {0, 0, 1}, {10, -57, -9, -24});
    check(cycling.status == la::SimplexStatus::optimal && near(cycling.objective, 1), "Bland rule avoids cycling");
    throws([] { la::simplex({{1, 2}}, {1}, {1}); }, "LP variable dimensions");
    throws([] { la::simplex({{1}}, {}, {1}); }, "LP bound dimensions");
}

// Use a fixed random seed to reproduce matrix identities and independent LP comparisons.
void randomized_properties() {
    std::mt19937 engine(72341);
    std::uniform_real_distribution<double> distribution(-4, 4);
    for (std::size_t trial = 0; trial < 40; ++trial) {
        const std::size_t n = 2+trial%5;
        la::Mat a(n, la::Vec(n));
        for (auto& row : a) for (auto& x : row) x = distribution(engine);
        // Make these matrices strongly diagonally dominant so solves have well-behaved references.
        for (std::size_t i = 0; i < n; ++i) a[i][i] += 4*static_cast<double>(n);
        la::Vec expected(n);
        for (auto& x : expected) x = distribution(engine);
        const auto b = la::multiply(a, expected);
        check(near(la::solve(a, b).particular, expected), "random solve");
        const auto lu = la::lu_decomposition(a);
        check(near(lu.solve(b), expected), "random LU solve");
        check(near(la::multiply(a, la::inverse(a)), la::identity(n)), "random inverse");
        eigen_residuals(a);
        // A^T*A is positive-definite here because A is nonsingular, giving a Cholesky test input.
        const auto spd = la::multiply(la::transpose(a), a);
        const auto l = la::cholesky(spd);
        check(near(la::multiply(l, la::transpose(l)), spd), "random Cholesky");
        eigen_residuals(spd);
        const auto qr = la::qr_decomposition(a);
        check(near(la::multiply(qr.Q, qr.R), a), "random QR");
        check(near(la::multiply(la::transpose(qr.Q), qr.Q), la::identity(n)), "random Q orthogonality");
    }
    for (std::size_t trial = 0; trial < 80; ++trial) {
        const std::size_t n = 2+trial%6;
        la::Mat a(n, la::Vec(n));
        for (auto& row : a) for (auto& x : row) x = distribution(engine);
        eigen_residuals(a);
        eigen_residuals(la::add(a, la::transpose(a)));
    }
    for (std::size_t trial = 0; trial < 20; ++trial) {
        la::Mat a(3, la::Vec(5));
        for (auto& row : a) for (auto& x : row) x = distribution(engine);
        const auto b = la::multiply(a, la::Vec{1, 2, 3, 4, 5});
        const auto result = la::solve(a, b);
        check(result.status == la::SolutionStatus::infinite && result.null_basis.size() == 2, "random underdetermined system");
        check(near(la::multiply(a, result.particular), b), "random underdetermined residual");
    }
    // Independently enumerate all vertices of bounded 2D LPs to check simplex.
    for (int trial = 0; trial < 60; ++trial) {
        la::Mat a{{1, 0}, {0, 1}};
        la::Vec b{10, 10};
        for (int i = 0; i < 5; ++i) {
            la::Vec row{distribution(engine), distribution(engine)};
            // Construct each bound so the point (2, 3) is feasible, including some negative bounds.
            b.push_back(2*row[0]+3*row[1]+std::abs(distribution(engine)));
            a.push_back(row);
        }
        const la::Vec c{distribution(engine), distribution(engine)};
        const auto result = la::simplex(a, b, c);
        check(result.status == la::SimplexStatus::optimal, "random LP status");
        la::Mat boundaries = a;
        la::Vec limits = b;
        // Include x >= 0 and y >= 0 as boundaries when enumerating feasible vertices.
        boundaries.push_back({-1, 0}); limits.push_back(0);
        boundaries.push_back({0, -1}); limits.push_back(0);
        double best = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < boundaries.size(); ++i)
            for (std::size_t j = i+1; j < boundaries.size(); ++j) {
                const auto& u = boundaries[i]; const auto& v = boundaries[j];
                // Intersect pairs of boundary lines; parallel pairs do not define a unique vertex.
                const double det = u[0]*v[1]-u[1]*v[0];
                if (std::abs(det) < 1e-10) continue;
                const la::Vec x{(limits[i]*v[1]-u[1]*limits[j])/det,
                                (u[0]*limits[j]-limits[i]*v[0])/det};
                bool feasible = true;
                for (std::size_t k = 0; k < boundaries.size(); ++k)
                    if (la::dot(boundaries[k], x) > limits[k]+1e-7) feasible = false;
                if (feasible) best = std::max(best, la::dot(c, x));
            }
        check(near(result.objective, best, 1e-7), "simplex versus vertex enumeration");
        for (std::size_t i = 0; i < a.size(); ++i)
            check(la::dot(a[i], result.solution) <= b[i]+1e-7, "random LP feasibility");
    }
}

// Keep the original global wrappers consistent with their documented limitations.
void compatibility() {
    Mat l, u;
    ::lu_decomposition({{2, 1}, {4, 3}}, l, u);
    check(near(la::multiply(l, u), la::Mat{{2, 1}, {4, 3}}), "legacy LU");
    throws<std::domain_error>([&] { ::lu_decomposition({{0, 1}, {1, 0}}, l, u); }, "legacy LU pivot guidance");
    check(near(::eigenvalues({{2, 0}, {0, 3}}), la::Vec{2, 3}), "legacy real eigenvalues");
    throws<std::domain_error>([] { ::eigenvalues({{0, -1}, {1, 0}}); }, "legacy complex guidance");
    check(near(::simplex_method({{1}}, {2}, {1}), la::Vec{2}), "legacy simplex");
    throws<std::domain_error>([] { ::simplex_method({{-1}}, {0}, {1}); }, "legacy simplex failure");
}
}

// Run each test group once and report the first failure or the total passing check count.
int main() {
    try {
        vectors(); matrices(); systems_and_decompositions(); eigen_cases();
        linear_programming(); randomized_properties(); compatibility();
        std::cout << "Passed " << checks << " checks.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Failed after " << checks << " checks: " << error.what() << '\n';
        return 1;
    }
}
