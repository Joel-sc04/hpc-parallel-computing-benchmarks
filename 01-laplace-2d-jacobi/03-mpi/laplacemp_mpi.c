/*
 * laplacemp_mpi.c
 * MPI version of the Laplace problem (Jacobi iteration on a 2D grid).
 *
 * Compile:  mpicc -O2 laplacemp_mpi.c -o laplacemp_mpi -lm
 * Run:      mpirun -np P ./laplacemp_mpi [n] [m]
 *
 * Strategy (1D block decomposition by rows):
 *   - The n rows of the matrix are split into P contiguous blocks, one per
 *     process. If n is not divisible by P, the first (n % P) processes get one
 *     extra row, so the code works for any n >= P.
 *   - Every process stores ONLY its own rows plus 2 extra "halo" (ghost) rows:
 *       local row 0           -> copy of the last row of the previous process
 *       local rows 1..local_n -> rows owned by this process
 *       local row local_n+1   -> copy of the first row of the next process
 *     so the memory per process is about (n/P) * m instead of n * m.
 *   - At the beginning of each iteration the halo rows are refreshed with
 *     MPI_Sendrecv (it cannot deadlock, unlike blocking Send/Recv pairs,
 *     and MPI_PROC_NULL makes the first and last process need no special case).
 *   - The error is the maximum over all the processes: MPI_Allreduce(MAX).
 *     Every process receives the same value, so all of them leave the while
 *     loop in the same iteration.
 *   - Time is measured with MPI_Wtime(), separating computation and
 *     communication (halo exchange + allreduce).
 */

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define PI (3.1415926535897932384626)

// Access to the local matrix (row-major, m columns). Local row index "i".
#define A_(i, j) A[(size_t)(i) * m + (j)]
#define ANEW_(i, j) Anew[(size_t)(i) * m + (j)]

int main(int argc, char **argv) {
  int me, nprocs;
  int i, j, iter = 0;
  int n = 100;
  int m = 100;

  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  // Replace N and M in case they are provided at runtime
  if (argc > 1)
    n = atoi(argv[1]);
  if (argc > 2)
    m = atoi(argv[2]);

  if (n < nprocs || n < 3 || m < 3) {
    if (me == 0)
      fprintf(stderr, "Error: need n >= number of processes and n, m >= 3 "
                      "(n=%d, m=%d, processes=%d)\n", n, m, nprocs);
    MPI_Finalize();
    return 1;
  }

  // ---------------------------------------------------------------------
  // Domain decomposition: rows first_row..last_row (global indices) belong
  // to this process. The first (n % nprocs) processes take one extra row.
  // ---------------------------------------------------------------------
  int base = n / nprocs;
  int rem = n % nprocs;
  int local_n = base + (me < rem ? 1 : 0);
  int first_row = me * base + (me < rem ? me : rem);
  int last_row = first_row + local_n - 1;

  // Neighbours (MPI_PROC_NULL turns the communication into a no-op)
  int up = (me > 0) ? me - 1 : MPI_PROC_NULL;
  int down = (me < nprocs - 1) ? me + 1 : MPI_PROC_NULL;

  // Local row l corresponds to global row (first_row + l - 1).
  // Interior points (the ones that are computed) are the global rows
  // 1..n-2, so process 0 skips global row 0 and the last process skips
  // global row n-1 (they are boundary conditions).
  int l_start = 1 + (first_row == 0 ? 1 : 0);
  int l_end = local_n - (last_row == n - 1 ? 1 : 0);

  // Local data, contiguous: (local_n + 2) rows of m floats. calloc sets all
  // the interior points (and the top/bottom boundaries) to zero.
  float *A = (float *)calloc((size_t)(local_n + 2) * m, sizeof(float));
  float *Anew = (float *)calloc((size_t)(local_n + 2) * m, sizeof(float));
  if (A == NULL || Anew == NULL) {
    fprintf(stderr, "Rank %d: not enough memory\n", me);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  // Set boundary conditions on the left and right columns, using the GLOBAL
  // row index g. The first (g = 0) and last (g = n-1) rows stay at zero.
  for (i = 1; i <= local_n; i++) {
    int g = first_row + i - 1;
    A_(i, 0) = sinf(PI * g / (n - 1));
    A_(i, m - 1) = sinf(PI * g / (n - 1)) * expf(-PI);
  }

  // If the maximum amount of change between two iterations is within
  // some tolerance, the outer loop will exit
  const float tol = 1.0e-3f;
  float error = 1.0f;
  int iter_max = 100;

  double t_comm = 0.0; // time in halo exchange + allreduce
  double t_comp = 0.0; // time in the three loop nests

  // Start the timer (all the processes start together)
  MPI_Barrier(MPI_COMM_WORLD);
  double t_start = MPI_Wtime();

  while (error > tol && iter < iter_max) {

    // 0) Halo exchange. Two MPI_Sendrecv calls:
    //    a) send my first row UP, receive the bottom halo from DOWN
    //    b) send my last row DOWN, receive the top halo from UP
    double t0 = MPI_Wtime();
    MPI_Sendrecv(&A_(1, 0), m, MPI_FLOAT, up, 0,
                 &A_(local_n + 1, 0), m, MPI_FLOAT, down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&A_(local_n, 0), m, MPI_FLOAT, down, 1,
                 &A_(0, 0), m, MPI_FLOAT, up, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    double t1 = MPI_Wtime();
    t_comm += t1 - t0;

    // 1) Calculate the new value of each local element from its neighbours
    for (i = l_start; i <= l_end; i++)
      for (j = 1; j < m - 1; j++)
        ANEW_(i, j) =
            (A_(i, j + 1) + A_(i, j - 1) + A_(i - 1, j) + A_(i + 1, j)) / 4;

    // 2) Local error = maximum of the sqrt of the absolute differences
    float my_error = 0.0f;
    for (i = l_start; i <= l_end; i++)
      for (j = 1; j < m - 1; j++)
        my_error = fmaxf(my_error, sqrtf(fabsf(ANEW_(i, j) - A_(i, j))));
    double t2 = MPI_Wtime();
    t_comp += (t2 - t1);

    // 2b) Global error = maximum of the local errors (same value in all ranks)
    MPI_Allreduce(&my_error, &error, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
    double t3 = MPI_Wtime();
    t_comm += t3 - t2;

    // 3) Update A with the values calculated into Anew
    for (i = l_start; i <= l_end; i++)
      for (j = 1; j < m - 1; j++)
        A_(i, j) = ANEW_(i, j);
    t_comp += MPI_Wtime() - t3;

    // Every ten iterations the error must be printed 
    iter++;
    if (me == 0 && iter % 10 == 0)
      printf("%5d, %0.6f\n", iter, error);
  }

  // Stop the timer. The reported time is the slowest process.
  double t_total = MPI_Wtime() - t_start;
  double max_total, max_comp, max_comm;
  MPI_Reduce(&t_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&t_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  if (me == 0) {
    const char *nodes_env = getenv("SLURM_JOB_NUM_NODES");
    int nodes = nodes_env ? atoi(nodes_env) : 1;
    printf("Size: %d x %d, processes: %d, iterations: %d\n", n, m, nprocs,
           iter);
    printf("Execution time: %f seconds\n", max_total);
    printf("Computation time: %f seconds, communication time: %f seconds\n",
           max_comp, max_comm);
    // One line easy to parse (used by run_mpi.sh / summarize.py)
    printf("RESULT,%d,%d,%d,%d,%d,%f,%f,%f\n", n, m, nodes, nprocs, iter,
           max_total, max_comp, max_comm);
  }

  // Free memory
  free(A);
  free(Anew);

  MPI_Finalize();
  return 0;
}
