#include "linear_algebra_lib.h"
int main() {
    Mat A = {{2, 1, -1, 8},
             {-3, -1, 2, -11},
             {-2, 1, 2, -3}};
    cout << "Original Matrix:\n";
    print_matrix(A);

    Mat r = gauss_jordan(A);
    cout << "Gauss-Jordan Elimination Result:\n";
    print_matrix(r);

    Vec v1 = {1, 2, 3};
    Vec v2 = {4, 5, 6};

    Vec cp = cross(v1, v2);
    cout << "Cross Product: ";
    for (double x : cp) cout << x << " ";
    cout << endl;

    Vec proj = projection(v1, v2);
    cout << "Projection of v1 on v2: ";
    for (double x : proj) cout << x << " ";
    cout << endl;

    return 0;
}
