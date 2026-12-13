/* Solution to the 2D Laplace equation using the iterative Jacobi scheme 
 * Usage:
 * Powershell:  ./laplace n m iter_max  
 * Code: laplace n m iter_max     */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Global Variables: 
    · A: the main matrix
    · Anew: the auxiliary matrix
    · n: number of rows
    · m: number of columns
*/
float **A;
float **Anew;
int n, m;

/* Allocate an n x m matrix as an array of row pointers (array of arrays). */
float **allocate_matrix(int rows, int cols)
{
    float **mat = (float **) malloc(rows * sizeof(float *));
    for (int i = 0; i < rows; i++) {
        mat[i] = (float *) malloc(cols * sizeof(float));
    }
    return mat;
}

/* Free the memory allocated for an n x m matrix. */
void free_matrix(float **mat, int rows)
{
    for (int i = 0; i < rows; i++) {
        free(mat[i]);
    }
    free(mat);
}

/* Main function */
int main(int argc, char **argv)
{  
    /* Reads n,m and iter_max values. 
    If not provided, use default values. */
    n = (argc > 1) ? atoi(argv[1]) : 512;
    m = (argc > 2) ? atoi(argv[2]) : 512;
    int iter_max = (argc > 3) ? atoi(argv[3]) : 1000;

    const float tol = 1.0e-6f;
    float error = 1.0f;
    int iter = 0;

    A = allocate_matrix(n, m);
    Anew = allocate_matrix(n, m);

    /* Initialize the matrices to 0*/
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            A[i][j] = 0.0f;
            Anew[i][j] = 0.0f;
        }
    }

    /* Set boundary conditions */
    for (int j = 0; j < m; j++) {
        A[0][j] = 0.0f;
        A[n - 1][j] = 0.0f;
    }
    for (int i = 0; i < n; i++) {
        A[i][0] = sinf(i * (float) M_PI / (n - 1));   /* Given boundary conditions in the problem*/
        A[i][m - 1] = expf(-M_PI) * sinf(i * (float) M_PI / (n - 1));
    }

    /* Copy boundary conditions to Anew */
    for (int j = 0; j < m; j++) {
        Anew[0][j] = A[0][j];
        Anew[n - 1][j] = A[n - 1][j];
    }
    for (int i = 0; i < n; i++) {
        Anew[i][0] = A[i][0];
        Anew[i][m - 1] = A[i][m - 1];
    }

    printf("Jacobi solver, %d x %d matrix, max %d iterations\n",
           n, m, iter_max);

    /* Start the timer */
    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    /* Main iteration loop. It will run until the error is below the tolerance or the maximum number of iterations is reached. */
    while (error > tol && iter < iter_max) {

        /* Update the interior points. The code runs through the matrix calculating the new values based on the current ones. */
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < m - 1; j++) {
                Anew[i][j] = 0.25f * (A[i - 1][j] + A[i + 1][j] +
                                       A[i][j - 1] + A[i][j + 1]);
            }
        }

        error = 0.0f;

        /* Calculate the maximum difference between the old and new values. */
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < m - 1; j++) {
                float diff = sqrtf(fabsf(Anew[i][j] - A[i][j]));
                if (diff > error) {
                    error = diff;
                }
            }
        }

        /* Copy the new values to the old matrix. */
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < m - 1; j++) {
                A[i][j] = Anew[i][j];
            }
        }

        if (iter % 10 == 0) {
            printf("%5d, %0.6f\n", iter, error);
        }
        iter++;
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double elapsed = (t_end.tv_sec - t_start.tv_sec) +
                      (t_end.tv_nsec - t_start.tv_nsec) / 1.0e9;

    printf("Total iterations: %d, final error: %0.6f\n", iter, error);
    printf("Elapsed time: %0.4f seconds\n", elapsed);

    free_matrix(A, n);
    free_matrix(Anew, n);

    return 0;
}
