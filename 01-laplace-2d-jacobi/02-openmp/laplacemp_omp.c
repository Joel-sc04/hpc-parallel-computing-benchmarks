/*
 * laplacemp_omp.c
 * OpenMP version of the Laplace problem (Jacobi iteration on a 2D grid).
 *
 * Compile:  gcc -O2 -fopenmp laplacemp_omp.c -o laplacemp_omp -lm
 * Run:      OMP_NUM_THREADS=X ./laplacemp_omp [n] [m]
 *
 * Idea: the three loop nests of the main loop (compute Anew, compute error,
 * copy Anew into A) have NO dependencies between different iterations of the
 * i loop, so each of them can be run in parallel with "parallel for".
 */

#include <math.h>
#include <omp.h>      // needed for omp_get_wtime() and omp_get_max_threads()
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI (3.1415926535897932384626)

int main(int argc, char **argv) {
  int i, j, iter = 0;
  int n = 100;
  int m = 100;

  // Replace N and M in case they are provided at runtime
  if (argc > 1)
    n = atoi(argv[1]);
  if (argc > 2)
    m = atoi(argv[2]);

  // The data is dynamically allocated
  float *A[n], *Anew[n];
  for (i = 0; i < n; i++) {
    A[i] = (float *)malloc(m * sizeof(float));
    Anew[i] = (float *)malloc(m * sizeof(float));
  }

  // All the interior points in the 2D matrix are zero.
  // Each row is independent, so this loop can also be parallel.
  // "j" must be private because every thread needs its own copy
  // (i is private automatically because it is the parallel loop variable).
  #pragma omp parallel for private(j)
  for (i = 1; i < n - 1; i++)
    for (j = 1; j < m - 1; j++)
      A[i][j] = 0;

  // Set boundary conditions (cheap loops, left sequential on purpose:
  // they are O(n+m) while the rest is O(n*m)).
  for (j = 0; j < m; j++) {
    A[0][j] = 0.f;
    A[n - 1][j] = 0.f;
  }
  for (i = 0; i < n; i++) {
    A[i][0] = sinf(PI * i / (n - 1));
    A[i][m - 1] = sinf(PI * i / (n - 1)) * expf(-PI);
  }

  // If the maximum amount of change between two iterations is within
  // some tolerance, the outer loop will exit
  const float tol = 1.0e-3f;
  float error = 1.0f;
  int iter_max = 100;

  // Start the timer (wall-clock time, not CPU time)
  double t_start = omp_get_wtime();

  // Main loop: iterate until error <= tol or iter_max iterations.
  // This while loop is NOT parallelized: each iteration needs the result of
  // the previous one (real dependency), so it must run sequentially.
  while (error > tol && iter < iter_max) {

    // 1) Calculate the new value of each element from its neighbours.
    //    Anew is only written and A is only read, and every (i,j) writes a
    //    different position -> no dependencies -> parallel.
    #pragma omp parallel for private(j)
    for (i = 1; i < n - 1; i++)
      for (j = 1; j < m - 1; j++)
        Anew[i][j] =
            (A[i][j + 1] + A[i][j - 1] + A[i - 1][j] + A[i + 1][j]) / 4;

    // 2) Compute error = maximum of the sqrt of the absolute differences.
    //    All threads update the same variable "error", so without care we
    //    would have a race condition. reduction(max:error) gives every
    //    thread a private copy and combines them with max at the end.
    error = 0.0f;
    #pragma omp parallel for private(j) reduction(max : error)
    for (i = 1; i < n - 1; i++)
      for (j = 1; j < m - 1; j++)
        error = fmaxf(error, sqrtf(fabsf(Anew[i][j] - A[i][j])));

    // 3) Update A with the values calculated into Anew.
    //    Each element is copied independently -> parallel.
    #pragma omp parallel for private(j)
    for (i = 1; i < n - 1; i++)
      for (j = 1; j < m - 1; j++)
        A[i][j] = Anew[i][j];

    // Every ten iterations the error must be printed
    // (done outside the parallel regions, so only one "thread" prints)
    iter++;
    if (iter % 10 == 0)
      printf("%5d, %0.6f\n", iter, error);
  }

  // Stop the timer and print the results
  double t_end = omp_get_wtime();
  printf("Size: %d x %d, threads: %d, iterations: %d\n", n, m,
         omp_get_max_threads(), iter);
  printf("Execution time: %f seconds\n", t_end - t_start);

  // Free memory
  for (i = 0; i < n; i++) {
    free(A[i]);
    free(Anew[i]);
  }

  return 0;
}
