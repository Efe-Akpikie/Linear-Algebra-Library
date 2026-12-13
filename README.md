# Linear Algebra Library in C++

A dependency-free C++17 learning project covering matrix operations, vector
geometry, decompositions, linear systems, and linear programming. The API uses
simple `std::vector` types and lives in the `linalg` namespace.

## Features

### Matrix Operations

- Matrix addition and subtraction
- Scalar multiplication
- Matrix multiplication and matrix–vector multiplication
- Transpose
- Identity and zero matrix construction
- Integer matrix powers (including negative powers for invertible matrices)
- Gauss–Jordan elimination
- Row Echelon Form (REF) and Reduced Row Echelon Form (RREF)
- Solving systems of linear equations
- Matrix inverse
- LU decomposition with partial pivoting
- Determinant (recursive)
- Rank and trace
- Null-space basis

### Vector Operations

- Vector addition and subtraction
- Scaling
- Dot and cross products
- Outer product
- Norm and normalization
- Distance between vectors
- Angle between vectors
- Standard and perpendicular projections
- Parallelism and orthogonality checks
- Linear combinations
- 2D rotation and shearing
- Reflection about an axis or across a plane given its normal

### Advanced Algorithms

- Gram–Schmidt orthogonalization (modified, with reorthogonalization)
- Householder QR decomposition
- Eigenvalues and eigenvectors, including complex results
- Least-squares approximation using QR
- Cholesky decomposition
- Two-phase simplex method for linear programming

## Build and run

Requires a C++17 compiler. No third-party numerical library is needed.

### GNU Make / MinGW

On Windows with MinGW, run these from PowerShell in the repository root:

```powershell
mingw32-make -j4
mingw32-make test
.\build\linear_algebra_demo.exe
```

On Linux/macOS with GNU Make:

```sh
make -j4
make test
./build/linear_algebra_demo
```

The build produces `build/liblinalg.a`, the demo, and (with `test`) the test
executable. `make clean` removes generated files from `build`.

### CMake (optional)

With CMake 3.16 or newer installed:

```sh
cmake -S . -B build-cmake
cmake --build build-cmake --config Release
ctest --test-dir build-cmake -C Release --output-on-failure
```

Use `-DLINALG_BUILD_EXAMPLES=OFF` and/or `-DBUILD_TESTING=OFF` for a library-only
build. Another CMake project can use `add_subdirectory(path/to/this/repo)` and
`target_link_libraries(my_app PRIVATE linalg::linalg)`. An installed library
also provides a `linalg` CMake config for `find_package(linalg CONFIG REQUIRED)`.

### Use the library

Include the umbrella header or only the module you need:

```cpp
#include <linalg/linalg.hpp>
// Or: <linalg/vector.hpp>, <linalg/matrix.hpp>,
// <linalg/decompositions.hpp>, <linalg/solvers.hpp>, <linalg/optimization.hpp>

int main() {
    const linalg::Mat A = {{2, 1}, {1, 3}};
    const linalg::Vec b = {5, 5};
    const auto result = linalg::solve(A, b);
    if (result.status == linalg::SolutionStatus::unique) {
        linalg::print_matrix({result.particular}); // 2 1
    }
}
```

For a standalone file `example.cpp`, after building with Make:

```sh
g++ -std=c++17 -Iinclude example.cpp build/liblinalg.a -o example
```

`main.cpp` is a runnable example of solving, reusable LU, inversion,
normalization, QR, least squares, complex eigenvalues, and simplex.

## Types and conventions

```cpp
using Vec = std::vector<double>;
using Mat = std::vector<Vec>; // rows, then columns: A[row][column]
using Complex = std::complex<double>;
using ComplexVec = std::vector<Complex>;
using ComplexMat = std::vector<ComplexVec>;
```

These aliases live in `linalg`. Matrices are dense, rectangular, and nonempty;
vectors are nonempty. Constructors `zeros` and `identity` require positive
dimensions. Entries and scalar inputs must be finite. An empty output list
can represent a trivial null space or a zero-dimensional span. `simplex` also
accepts an empty constraint list and empty bounds to represent an unconstrained
problem with nonnegative variables.

Operations return new values and do not modify caller inputs. Shape errors,
nonfinite input, and invalid tolerances throw `std::invalid_argument`.
Undefined operations (such as normalizing zero or inverting a singular matrix)
throw `std::domain_error`. Eigenvalue iteration throws `std::runtime_error` if
it does not converge or eigenvectors cannot be resolved at the requested tolerance.

Numerical routines accept a positive `tolerance`, defaulting to `1e-12`.
Elimination uses the largest absolute input coefficient as its scale, and LU,
triangular solves, and Cholesky use a similar matrix-relative threshold.
Gram–Schmidt tests residuals after normalizing input rows. Vector direction
checks compare normalized directions/dot products. Simplex scales constraint
coefficients and the objective before applying its absolute tableau tolerance.
These are floating-point calculations; compare results approximately.

## Matrix API

All names below are in `linalg`.

| Call | Result / requirement |
| --- | --- |
| `add(A, B)`, `subtract(A, B)` | Same-shaped matrix arithmetic |
| `scale(A, factor)` | Scalar multiplication |
| `multiply(A, B)`, `multiply(A, x)` | Matrix or matrix–vector product |
| `transpose(A)` | Transposed matrix |
| `zeros(rows, columns)`, `identity(n)` | Matrix construction |
| `power(A, integer)` | Square matrix; negative powers require invertibility |
| `ref(A)`, `rref(A)`, `gauss_jordan(A)` | Row reduction with pivot selection; Gauss–Jordan returns RREF |
| `solve(A, b)` | `LinearSolution`, described below; rectangular systems supported |
| `inverse(A)` | Inverse of a nonsingular square matrix |
| `lu_decomposition(A)` | Reusable pivoted `LUResult`; square and nonsingular |
| `determinant(A)` | Recursive cofactor expansion; square matrices |
| `rank(A)`, `trace(A)` | Numerical rank; trace requires a square matrix |
| `null_space(A)` | A list of basis vectors for `A*x = 0` |
| `print_matrix(A[, stream])` | Writes rows to `std::cout` or a supplied stream |

### Linear systems

`solve(A, b)` returns:

- `status`: `SolutionStatus::unique`, `infinite`, or `inconsistent`.
- `particular`: one solution, or empty if inconsistent.
- `null_basis`: basis vectors for the homogeneous system, empty for a unique solution.

For infinitely many solutions, every solution has the form
`particular + t0 * null_basis[0] + t1 * null_basis[1] + ...`.

```cpp
const auto result = linalg::solve({{1, 2, 3}, {2, 4, 6}}, {4, 8});
// result.status == linalg::SolutionStatus::infinite
// result.particular == {4, 0, 0}
// result.null_basis == {{-2, 1, 0}, {-3, 0, 1}}
```

### LU and triangular systems

```cpp
const linalg::Mat A = {{0, 2}, {1, 3}};
const auto lu = linalg::lu_decomposition(A);
const auto x = lu.solve({4, 7}); // {1, 2}
const auto y = lu.solve({2, 4}); // {1, 1}; reuse the same factorization
```

`LUResult` contains `L`, `U`, `permutation`, `swaps`, and `tolerance`.
Row `i` of the permuted matrix is `A[permutation[i]]`, so **P*A = L*U**.
`forward_substitution(L, b)` and `back_substitution(U, b)` are also available
for nonsingular lower/upper triangular systems.

## Vector API

| Call | Result / convention |
| --- | --- |
| `add(a, b)`, `subtract(a, b)`, `scale(v, factor)` | Vector arithmetic |
| `dot(a, b)`, `cross(a, b)` | Cross product requires 3D |
| `outer_product(a, b)` | Matrix with entry `a[i] * b[j]` |
| `norm(v)`, `normalize(v)` | Euclidean length and unit vector; normalization rejects zero |
| `distance(a, b)` | Euclidean distance |
| `angle_between(a, b)` | Radians in `[0, pi]`; both vectors must be nonzero |
| `projection(a, b)` | Projection of `a` onto nonzero `b` |
| `perp_projection(a, b)` | Component of `a` perpendicular to `b` |
| `is_parallel(a, b)` | Includes antiparallel; rejects zero directions |
| `is_orthogonal(a, b)` | Zero vectors count as orthogonal |
| `linear_combination(vectors, weights)` | One weight per row vector |
| `rotate(v, degrees)` | 2D, counterclockwise, **degrees** |
| `shear(v, shx, shy)` | 2D: `{x + shx*y, y + shy*x}` |
| `reflection(v, axis)` | Reflection about the line along nonzero `axis` |
| `reflect_across_normal(v, normal)` | Reflection across the hyperplane perpendicular to `normal` |

## Advanced API

### Gram–Schmidt, QR, least squares, and Cholesky

```cpp
// Gram–Schmidt treats the input ROWS as vectors and drops dependent rows.
const auto basis = linalg::gram_schmidt({{3, 4, 0}, {1, 0, 1}});

const linalg::Mat A = {{1, 0}, {1, 1}, {1, 2}};
const auto qr = linalg::qr_decomposition(A);
// qr.Q is m*m; qr.R is m*n; A = Q*R and Q^T*Q = I.

const auto fit = linalg::least_squares(A, {1, 2, 2});
// {7/6, 1/2}: fit y = intercept + slope*x.

const auto L = linalg::cholesky({{4, 2}, {2, 3}});
// For symmetric positive-definite A, A = L*transpose(L).
```

QR supports tall, wide, and rank-deficient matrices. Least squares currently
requires at least as many rows as columns and full column rank. It rejects
underdetermined or rank-deficient problems rather than returning a pseudoinverse.

### Eigenvalues and eigenvectors

```cpp
const auto eigen = linalg::eigendecomposition({{0, -1}, {1, 0}});
// eigen.values contains +i and -i (order is unspecified).
// Column j of eigen.vectors corresponds to eigen.values[j].
// eigen.has_full_eigenbasis reports whether independent vectors were found.

const auto values = linalg::eigenvalues({{2, 1}, {1, 2}});
const auto vectors = linalg::eigenvectors({{2, 1}, {1, 2}});
```

The solver reduces a real square matrix to Hessenberg form and uses complex
shifted QR iteration. Eigenvectors are normalized complex vectors. Repeated
eigenvalues are grouped at the numerical tolerance; a defective matrix returns
valid, possibly repeated vectors and sets `has_full_eigenbasis` to `false`.
The flag is a numerical estimate, not an exact algebraic certificate.

All three calls accept `(A, tolerance, max_iterations)`, with an iteration limit
of `10000` by default. Eigenvalues/eigenvectors can be sensitive for nearly
defective matrices; this educational implementation is intended for small matrices.

### Simplex method

The problem convention is **maximize c^T*x**, subject to **A*x <= b** and **x >= 0**.
Negative entries of `b` are supported through a phase-one feasibility problem.

```cpp
const auto result = linalg::simplex(
    {{1, 1}, {1, 0}, {0, 1}}, // constraints
    {4, 2, 3},              // upper bounds
    {3, 2}                  // objective: 3*x + 2*y
);
if (result.status == linalg::SimplexStatus::optimal) {
    // result.solution == {2, 2}; result.objective == 10
}
```

The result includes `status`, `solution`, `objective`, and `iterations`.
Statuses are `optimal`, `infeasible`, `unbounded`, and `iteration_limit`.
Nonoptimal results have an empty solution; their objective is infinity for
unbounded problems and NaN otherwise. Both phases share the iteration budget.
Use `(A, b, c, tolerance, max_iterations)` to override defaults. Bland's variable
selection rule handles degenerate cases without the usual cycling issue.

For minimization, negate `c` and negate the returned optimal objective. Convert
a `>=` constraint by negating its row and bound; encode equality with two
opposite inequalities. Unrestricted variables must be split into positive and
negative parts by the caller.

## Layout and compatibility

- `include/linalg/`: public headers, separated by topic.
- `matrix_operations.cpp`, `matrix_advanced.cpp`: matrix arithmetic and reduction.
- `vector_geometry.cpp`: vector arithmetic and geometry.
- `advanced_algorithms.cpp`: LU, Gram–Schmidt, QR, Cholesky.
- `solvers.cpp`, `eigen.cpp`, `optimization.cpp`: linear systems, eigenpairs, simplex.
- `detail/validation.hpp`: internal validation and elimination helpers.
- `tests/test_linalg.cpp`: dependency-free numerical and error-handling tests.

The original `linear_algebra_lib.h` remains a source-compatibility entry point
for existing global function names. It no longer imports the entire `std`
namespace: callers should write `std::cout`, `std::vector`, etc.
Its old three-argument `lu_decomposition(A, L, U)` cannot return a permutation,
so it retains unpivoted LU and throws if a usable pivot is absent. The new
`linalg::lu_decomposition(A)` supports pivoting. The old global `eigenvalues(A)`
returns real values and throws for non-real results; use `linalg::eigenvalues`
for complex results. The old `simplex_method(A, b, c)` returns only an optimal
solution and throws on other statuses; prefer `linalg::simplex` for details.

## Tests and scope

Tests cover the public operations, invalid inputs, singular/dependent systems,
LU/QR/Cholesky reconstruction, orthogonality, eigenpair residuals, and simplex
feasibility/statuses. Deterministic random cases check numerical identities;
bounded 2D simplex results are compared with independent vertex enumeration.

This is a small dense-matrix learning library using `double`, not an optimized
numerical backend. Recursive determinants have factorial cost. Matrix inverses
are provided for exploration; use `solve` or reusable LU to solve equations.
Sparse storage, arbitrary precision, SVD, and pseudoinverses are outside the
current feature set.
