// Small executable examples showing how the public linalg API fits together.

#include <linalg/linalg.hpp>
#include <iostream>
#include <stdexcept>


// Demonstrate the main workflows; print an error and return failure if an operation throws.
int main() {
    try {
        // Solve the same linear system directly and with a reusable LU factorization.
        const linalg::Mat a = {{2, 1, -1}, {-3, -1, 2}, {-2, 1, 2}};
        const linalg::Vec b = {8, -11, -3};
        const auto solution = linalg::solve(a, b);
        if (solution.status == linalg::SolutionStatus::unique) {
            std::cout << "Solution to A*x = b: ";
            for (double x : solution.particular) std::cout << x << ' ';
            std::cout << '\n';
        }
        const auto lu = linalg::lu_decomposition(a);
        std::cout << "Solution using reusable pivoted LU: ";
        for (double x : lu.solve(b)) std::cout << x << ' ';
        std::cout << "\n\nInverse:\n";
        linalg::print_matrix(linalg::inverse(a));

        // Normalize a vector and inspect the orthogonal factor from QR.
        const linalg::Vec v = {3, 4};
        std::cout << "\nUnit vector: ";
        for (double x : linalg::normalize(v)) std::cout << x << ' ';
        std::cout << "\n\nQ from Householder QR:\n";
        linalg::print_matrix(linalg::qr_decomposition(a).Q);

        // Fit y = intercept + slope*x to three points using least squares.
        const auto fit = linalg::least_squares({{1, 0}, {1, 1}, {1, 2}}, {1, 2, 2});
        std::cout << "\nLeast-squares line: y = " << fit[0] << " + " << fit[1] << "*x\n";
        // A quarter-turn matrix illustrates why real matrices can need complex eigenvalues.
        const auto eigen = linalg::eigendecomposition({{0, -1}, {1, 0}});
        std::cout << "Rotation matrix eigenvalues: ";
        for (auto value : eigen.values) std::cout << value << ' ';
        std::cout << '\n';

        // Maximize 3*x + 2*y with three upper-bound constraints and nonnegative variables.
        const auto lp = linalg::simplex({{1, 1}, {1, 0}, {0, 1}}, {4, 2, 3}, {3, 2});
        if (lp.status == linalg::SimplexStatus::optimal)
            std::cout << "Maximum of 3*x + 2*y: " << lp.objective << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
