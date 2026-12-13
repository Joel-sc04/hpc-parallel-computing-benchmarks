/* Optimized solution to the 2D Laplace equation using the iterative Jacobi scheme 
 * Usage:
 * Powershell:  ./laplace_optimized n m iter_max  
 * Code: laplace_optimized n m iter_max     */


#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Global variables:
    · A: the main matrix (1D array) (simple pointers)
    · Anew: the auxiliary matrix (1D array) (simple pointers)
    · n: number of rows
    · m: number of columns
*/
float *A;
float *Anew;
int n, m;

/* Main function */
int main(int argc, char **argv)
{   /* Reads n,m and iter_max values. 
    If not provided, use default values. */
    n = (argc > 1) ? atoi(argv[1]) : 512;
    m = (argc > 2) ? atoi(argv[2]) : 512;
    int iter_max = (argc > 3) ? atoi(argv[3]) : 1000;

    const float tol = 1.0e-6f;
    float error = 1.0f;
    int iter = 0;

    /* Instead of allocating 2D arrays, we use 1D arrays and index them as A[i*m + j] */
    A = (float *) malloc((size_t) n * m * sizeof(float));
    Anew = (float *) malloc((size_t) n * m * sizeof(float));

    /* Initialize the matrices to 0 */
    for (int i = 0; i < n * m; i++) {
        A[i] = 0.0f;
        Anew[i] = 0.0f;
    }

    for (int j = 0; j < m; j++) {
        A[0 * m + j] = 0.0f;
        A[(n - 1) * m + j] = 0.0f;
    }
    /* Set boundary conditions. We use the same physical problem as the previous version, only the indexing changed from A[i][j] to A[i*m + j] */
    for (int i = 0; i < n; i++) {
        A[i * m + 0] = sinf(i * (float) M_PI / (n - 1));
        A[i * m + (m - 1)] = expf(-M_PI) * sinf(i * (float) M_PI / (n - 1));
    }
    for (int j = 0; j < m; j++) {
        Anew[0 * m + j] = A[0 * m + j];
        Anew[(n - 1) * m + j] = A[(n - 1) * m + j];
    }
    for (int i = 0; i < n; i++) {
        Anew[i * m + 0] = A[i * m + 0];
        Anew[i * m + (m - 1)] = A[i * m + (m - 1)];
    }

    printf("Jacobi solver (optimized), %d x %d matrix, max %d iterations\n",
           n, m, iter_max);

    /* Start the timer */
    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    /* Main iteration loop. It will run until the error is below the tolerance or the maximum number of iterations is reached. */
    while (error > tol && iter < iter_max) {
        /* 'restrict' keyword to hint the compiler for optimization, as it indicates that the pointers will not alias each other */
        float *restrict a = A;
        float *restrict anew = Anew;
        error = 0.0f;

        /* Update the interior points. The code runs through the matrix calculating the new values based on the current ones. */
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < m - 1; j++) {
                int idx = i * m + j;
                anew[idx] = 0.25f * (a[idx - m] + a[idx + m] +
                                      a[idx - 1] + a[idx + 1]);
                float diff = sqrtf(fabsf(anew[idx] - a[idx]));
                if (diff > error) {
                    error = diff;
                }
            }
        }

        /* Swap the pointers for the next iteration */
        float *tmp = A;
        A = Anew;
        Anew = tmp;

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

    free(A);
    free(Anew);

    return 0;
}
