// laplace_acc.c -- OpenACC version of laplace.c (2D Laplace, Jacobi method)
//
// Design notes (what we changed with respect to laplace.c and why):
//  * A and Anew are ONE contiguous block each (flat arrays, IDX(i,j)) instead of
//    an array of row pointers. With pointers-to-rows OpenACC would need a deep
//    copy (n small transfers + attaching every row pointer); with a flat array a
//    single copy moves everything, and the layout is the same one the GPU wants.
//  * The matrices are moved only twice: A goes host->device before the while
//    loop and device->host after it. Anew is created on the device and never
//    visits the host.
//  * The three loops of every iteration (stencil, error, copy) are three
//    separate kernels, as in the sequential program and in the lab guide.
//  * The output (iter, error every 10 iterations) is exactly the same as in
//    laplace.c. The only extra output goes to stderr ("Time: ...").
//
// Launch configuration (chosen at compile time, see run_all.sh):
//   -DCOMPILER_DEFAULT      let the compiler choose gangs / vector length
//   -DVLEN=<32|64|128|..>   vector_length (always a multiple of the warp size)
//   -DNGANGS=<n>            num_gangs (optional)
// If nothing is given: vector_length(128) and the compiler chooses num_gangs.
//
// Sequential build of this same file also works (pragmas are ignored):
//   gcc -O2 -Wno-unknown-pragmas laplace_acc.c -o main_seq_acc -lm

#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PI (3.1415926535897932384626)

#ifndef VLEN
#define VLEN 128
#endif

// ACC_CFG is the list of launch-configuration clauses added to every kernel
#if defined(COMPILER_DEFAULT)
#define ACC_CFG
#elif defined(NGANGS)
#define ACC_CFG num_gangs(NGANGS) vector_length(VLEN)
#else
#define ACC_CFG vector_length(VLEN)
#endif

// _Pragma lets us put the macro ACC_CFG inside the directive
#define STR_(x) #x
#define PRAGMA(x) _Pragma(STR_(x))

// Element (i,j) of an n x m row-major matrix stored in one block
#define IDX(i, j) ((size_t)(i) * (size_t)m + (size_t)(j))

static double wall_time(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
  int i, j, iter = 0;
  int n = 100;
  int m = 100;

  // Replace N and M in case are provided at runtime
  if (argc > 1)
    n = atoi(argv[1]);
  if (argc > 2)
    m = atoi(argv[2]);

  const size_t total = (size_t)n * (size_t)m;

  // The data is dynamically allocated (one block per matrix)
  float *A = (float *)malloc(total * sizeof(float));
  float *Anew = (float *)malloc(total * sizeof(float));
  if (A == NULL || Anew == NULL) {
    fprintf(stderr, "Error: not enough memory for a %d x %d matrix\n", n, m);
    return 1;
  }

  // All the interior points in the 2D matrix are zero
  for (i = 1; i < n - 1; i++)
    for (j = 1; j < m - 1; j++)
      A[IDX(i, j)] = 0;

  // set boundary conditions (same order and same expressions as laplace.c)
  for (j = 0; j < m; j++) {
    A[IDX(0, j)] = 0.f;
    A[IDX(n - 1, j)] = 0.f;
  }
  for (i = 0; i < n; i++) {
    A[IDX(i, 0)] = sinf(PI * i / (n - 1));
    A[IDX(i, m - 1)] = sinf(PI * i / (n - 1)) * expf(-PI);
  }

  const float tol = 1.0e-3f;
  float error = 1.0f;
  int iter_max = 100;

  double t0 = wall_time();

  // A: host -> device at the beginning, device -> host at the end (copy).
  // Anew: only exists on the device (create), it never travels.
#pragma acc data copy(A[0 : total]) create(Anew[0 : total])
  {
    // Main loop: iterate until error <= tol a maximum of iter_max iterations.
    // This loop stays sequential: iteration k+1 needs the A produced by k.
    while (error > tol && iter < iter_max) {

      // Kernel 1: stencil. Every Anew[i][j] only READS A, so all the
      // (n-2)*(m-2) iterations are independent.
      PRAGMA(acc parallel loop gang vector collapse(2) ACC_CFG present(A, Anew))
      for (int ii = 1; ii < n - 1; ii++)
        for (int jj = 1; jj < m - 1; jj++)
          Anew[IDX(ii, jj)] = (A[IDX(ii, jj + 1)] + A[IDX(ii, jj - 1)] +
                               A[IDX(ii - 1, jj)] + A[IDX(ii + 1, jj)]) / 4;

      // Kernel 2: error = max of sqrt(|Anew - A|). All the threads update the
      // same scalar, so we need reduction(max:error). The max is exact, so the
      // result does not depend on the order and equals the sequential one.
      error = 0.0f;
      PRAGMA(acc parallel loop gang vector collapse(2) reduction(max : error) ACC_CFG present(A, Anew))
      for (int ii = 1; ii < n - 1; ii++)
        for (int jj = 1; jj < m - 1; jj++)
          error = fmaxf(error, sqrtf(fabsf(Anew[IDX(ii, jj)] - A[IDX(ii, jj)])));

      // Kernel 3: copy Anew -> A (independent, reads Anew, writes A)
      PRAGMA(acc parallel loop gang vector collapse(2) ACC_CFG present(A, Anew))
      for (int ii = 1; ii < n - 1; ii++)
        for (int jj = 1; jj < m - 1; jj++)
          A[IDX(ii, jj)] = Anew[IDX(ii, jj)];

      // Every ten iterations the error must be printed
      iter++;
      if (iter % 10 == 0)
        printf("%5d, %0.6f\n", iter, error);
    }
  }

  double t1 = wall_time();
  // Time of the data region (transfers + iterations), only on stderr so that
  // stdout is identical to the sequential program.
  fprintf(stderr, "Time: %.6f\n", t1 - t0);

  free(A);
  free(Anew);
  return 0;
}
