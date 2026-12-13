// Two-phase simplex for maximizing c^T*x subject to A*x <= b and x >= 0.

#include "include/linalg/optimization.hpp"
#include "include/linalg/vector.hpp"
#include "detail/validation.hpp"
#include <algorithm>
#include <limits>
#include <utility>

namespace linalg {
namespace {

// Mutable simplex state for equality constraints plus a canonical objective row.
// Columns contain original variables, slack/surplus variables, then artificial variables;
// the final entry of every row is its right-hand side.
struct Tableau {
    // Constraint rows; basis[i] is the basic variable represented by row i.
    Mat rows;
    // Negative reduced costs followed by the current objective value.
    Vec objective;
    // Indices of basic variables, whose columns form the current identity block.
    std::vector<std::size_t> basis;
    // Absolute cutoff in the scaled tableau for zero coefficients and ratio ties.
    double tolerance;
    // Pivots performed so far; the counter is shared by both phases.
    std::size_t iterations = 0;
    // Maximum permitted pivots before returning iteration_limit.
    std::size_t limit;

    // Replace one basic variable with the entering variable by Gauss-Jordan elimination.
    void pivot(std::size_t leaving, std::size_t entering) {
        // Normalize the pivot row, then clear the entering column from all other rows.
        const double divisor = rows[leaving][entering];
        for (auto& x : rows[leaving]) x /= divisor;
        rows[leaving][entering] = 1;
        for (std::size_t i = 0; i < rows.size(); ++i) if (i != leaving) {
            const double factor = rows[i][entering];
            for (std::size_t j = 0; j < objective.size(); ++j) rows[i][j] -= factor*rows[leaving][j];
            rows[i][entering] = 0;
        }
        // Keep the objective consistent with the same change of basic variables.
        const double factor = objective[entering];
        for (std::size_t j = 0; j < objective.size(); ++j) objective[j] -= factor*rows[leaving][j];
        objective[entering] = 0;
        basis[leaving] = entering;
        ++iterations;
    }

    // Install a maximization objective and eliminate its current basic-variable coefficients.
    void set_objective(const Vec& costs) {
        objective.assign(costs.size()+1, 0);
        for (std::size_t j = 0; j < costs.size(); ++j) objective[j] = -costs[j];
        // Subtract basic-variable rows so their objective coefficients become zero.
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const double factor = objective[basis[i]];
            for (std::size_t j = 0; j < objective.size(); ++j) objective[j] -= factor*rows[i][j];
        }
    }

    // Pivot until optimal, unbounded, or out of iterations. Only the first
    // allowed_columns variables may enter, excluding artificial variables in phase two.
    SimplexStatus optimize(std::size_t allowed_columns) {
        while (true) {
            // Bland's rule: smallest variable index enters; smallest basis index breaks ties.
            std::size_t entering = allowed_columns;
            for (std::size_t j = 0; j < allowed_columns; ++j)
                if (objective[j] < -tolerance) { entering = j; break; }
            // No negative reduced cost means no nonbasic variable can improve this maximum.
            if (entering == allowed_columns) return SimplexStatus::optimal;
            std::size_t leaving = rows.size();
            // The minimum nonnegative ratio keeps every basic variable nonnegative after the pivot.
            double best = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < rows.size(); ++i) {
                if (rows[i][entering] <= tolerance) continue;
                const double ratio = std::max(0.0, rows[i].back()) / rows[i][entering];
                if (ratio < best-tolerance || (std::abs(ratio-best) <= tolerance &&
                    (leaving == rows.size() || basis[i] < basis[leaving]))) {
                    best = ratio;
                    leaving = i;
                }
            }
            // If no constraint limits the entering variable, the objective can grow without bound.
            if (leaving == rows.size()) return SimplexStatus::unbounded;
            if (iterations >= limit) return SimplexStatus::iteration_limit;
            pivot(leaving, entering);
        }
    }
};
}

// Construct a feasible basis in phase one, then optimize the caller's objective in phase two.
SimplexResult simplex(const Mat& a, const Vec& b, const Vec& c,
                      double tolerance, std::size_t max_iterations) {
    detail::vector(c); detail::finite(b); detail::tolerance(tolerance);
    if (a.size() != b.size()) throw std::invalid_argument("simplex requires one bound per constraint");
    if (!a.empty() && detail::matrix(a) != c.size())
        throw std::invalid_argument("simplex requires one objective coefficient per variable");
    const auto m = a.size(), n = c.size();
    const auto artificial_count = static_cast<std::size_t>(std::count_if(b.begin(), b.end(), [](double x) { return x < 0; }));
    // Reserve one slack/surplus column per constraint and one artificial column per negative bound.
    const auto total = n+m+artificial_count;
    Tableau table{Mat(m, Vec(total+1, 0)), Vec(total+1, 0), std::vector<std::size_t>(m), tolerance, 0, max_iterations};
    std::size_t artificial = n+m;
    for (std::size_t i = 0; i < m; ++i) {
        double row_scale = 0;
        for (double x : a[i]) row_scale = std::max(row_scale, std::abs(x));
        if (row_scale == 0) row_scale = 1;
        // Flip negative-bound rows so their right-hand side is nonnegative.
        // They need a surplus variable (-1) and an artificial variable (+1) for a starting basis.
        const double sign = b[i] < 0 ? -1.0 : 1.0;
        for (std::size_t j = 0; j < n; ++j) table.rows[i][j] = sign*a[i][j]/row_scale;
        table.rows[i][n+i] = sign;
        table.rows[i].back() = std::abs(b[i])/row_scale;
        if (b[i] < 0) {
            table.basis[i] = artificial;
            table.rows[i][artificial++] = 1;
        } else table.basis[i] = n+i;
    }
    // Centralize nonoptimal results: no solution vector, plus infinity or NaN as documented.
    const auto failure = [&](SimplexStatus status) {
        const double objective = status == SimplexStatus::unbounded ?
            std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
        return SimplexResult{status, {}, objective, table.iterations};
    };
    // Phase one maximizes minus the sum of artificial variables.
    // Its optimum must be zero for the original constraints to be feasible.
    if (artificial_count > 0) {
        Vec phase_one(total, 0);
        for (std::size_t j = n+m; j < total; ++j) phase_one[j] = -1;
        table.set_objective(phase_one);
        const auto status = table.optimize(total);
        if (status == SimplexStatus::iteration_limit) return failure(status);
        if (status != SimplexStatus::optimal || table.objective.back() < -tolerance)
            return failure(SimplexStatus::infeasible);
        // Remove artificial basic variables; zero redundant equations can be discarded.
        for (std::size_t i = 0; i < table.rows.size();) {
            if (table.basis[i] < n+m) { ++i; continue; }
            std::size_t entering = n+m;
            for (std::size_t j = 0; j < n+m; ++j)
                if (std::abs(table.rows[i][j]) > tolerance &&
                    std::find(table.basis.begin(), table.basis.end(), j) == table.basis.end()) {
                    entering = j;
                    break;
                }
            if (entering == n+m) {
                table.rows.erase(table.rows.begin()+i);
                table.basis.erase(table.basis.begin()+i);
            } else {
                if (table.iterations >= max_iterations) return failure(SimplexStatus::iteration_limit);
                table.pivot(i, entering);
                ++i;
            }
        }
    }
    // Phase two restores the caller's objective; artificial variables are no longer allowed to enter.
    Vec costs(total, 0);
    double objective_scale = 0;
    for (double x : c) objective_scale = std::max(objective_scale, std::abs(x));
    if (objective_scale == 0) objective_scale = 1;
    for (std::size_t j = 0; j < n; ++j) costs[j] = c[j]/objective_scale;
    table.set_objective(costs);
    const auto status = table.optimize(n+m);
    if (status != SimplexStatus::optimal) return failure(status);
    // Read original basic variables from the final rows; all nonbasic variables equal zero.
    Vec solution(n, 0);
    for (std::size_t i = 0; i < table.rows.size(); ++i)
        if (table.basis[i] < n) solution[table.basis[i]] = std::max(0.0, table.rows[i].back());
    const double objective = dot(c, solution);
    return {SimplexStatus::optimal, std::move(solution), objective, table.iterations};
}
}
