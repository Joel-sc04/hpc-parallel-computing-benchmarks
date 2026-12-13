# High-Performance Computing: Parallelization Benchmarks in C & CUDA

Shared-memory (**OpenMP**), distributed-memory (**MPI**), and GPU (**OpenACC** & **CUDA**) parallelization, performance modeling, and hardware profiling of two computational physics simulations.

Developed by **Joel Sánchez** and **Rubén Moreno** as part of the *Parallel Programming* coursework in the MSc in Modelling for Science and Engineering (UAB).

---

## 1. Benchmark Suite & Parallelization Strategies

### Problem A: 2D Laplace Heat Equation (`01-laplace-2d-jacobi/`)
Iterative Jacobi stencil solver for steady-state 2D heat diffusion ($tol = 10^{-3}$, up to 100 iterations)[cite: 2, 21, 31].
* **OpenMP (`01-openmp`):** Loop-level parallelism (`#pragma omp parallel for`) across row iterations with `reduction(max:error)` and private inner loop indices[cite: 30, 32].
* **MPI (`02-mpi`):** 1D block row decomposition supporting arbitrary $n \ge P$ (remainder distribution), ghost/halo row exchanges via deadlock-free `MPI_Sendrecv` with `MPI_PROC_NULL`, and global convergence via `MPI_Allreduce`[cite: 20, 21, 22, 23].
* **OpenACC (`03-openacc-gpu`):** Flattened 1D contiguous arrays (`IDX(i,j)`) to avoid deep copies, structured data regions (`copy(A) create(Anew)`) minimizing PCIe transfers to once per run, `collapse(2)` for coalesced global memory access, and Nsight Systems / Nsight Compute profiling[cite: 1, 2, 3, 6].

### Problem B: Wildfire & Extinguishing Simulation (`02-wildfire-extinguisher-sim/`)
Multi-phase spatial simulation combining 10-step 2D heat diffusion with autonomous firefighting agent pathfinding and radial cooling (`extinguishing.c`, v1.4)[cite: 10, 11, 36, 37, 43, 44].
* **OpenMP (`01-openmp`):** Single persistent `#pragma omp parallel` region to eliminate thread-spawn overhead, loop fusion of stencil update and residual reduction, `atomic write` for focal point deactivation, and **dynamic row-band partitioning** (`schedule(dynamic,1)`) to eliminate race conditions during overlapping team cooling circles without atomics[cite: 36, 37, 38, 39].
* **MPI (`02-mpi`):** Hybrid data/replicated design—1D row partitioning of the large temperature grid (`surface`) with per-step halo exchanges (`MPI_Sendrecv`), while replicating lightweight agent/focal point lists across ranks to avoid synchronization overhead[cite: 10, 11, 12, 13].
* **CUDA (`03-cuda-gpu`):** Full 8-kernel GPU pipeline with ping-pong surface buffers, fused stencil + warp-shuffle/bit-pattern `atomicMax` residual reduction, non-fusable FP arithmetic (`__fmul_rn`/`__fadd_rn`) for bit-exact CPU parity, and a two-pass atomic counting scheme (`atomicAdd` + `atomicExch`) for order-independent radial team cooling[cite: 43, 44, 45, 46, 50].

---

## 2. Experimental Results & Hardware Summary

> *Full strong-scaling tables, hardware topology specs, and Nsight profiling analyses are detailed in each directory's PDF report.*

### 2D Laplace Equation (Jacobi Solver)
| Paradigm | Hardware / Cluster | Problem Size | Peak Speedup | Key Findings & Bottlenecks |
| :--- | :--- | :---: | :---: | :--- |
| **OpenMP** | UAB Aolin (6 physical cores / 12 HT)[cite: 33] | $2500^2$ – $6500^2$[cite: 33] | **5.98x** ($2500^2$, 12T)[cite: 34] | Memory-bandwidth bound ("memory jam"); ~61–67% efficiency at 6 physical cores[cite: 34, 35]. |
| **MPI** | UAB Wilma (4 nodes, 48 cores)[cite: 24, 25] | $2500^2$ – $6500^2$[cite: 25] | **33.53x** ($2500^2$, 48P)[cite: 26] | Cache-resident computation on small grids at 48P (70% eff.); spreading ranks across nodes reduces memory contention[cite: 26, 27]. |
| **OpenACC** | NVIDIA GeForce RTX 5070 (48 SMs)[cite: 4] | $500^2$ – $5000^2$[cite: 4] | **38.11x** ($5000^2$)[cite: 5] | Fixed ~0.21s runtime startup dominates $500^2$ (0.63x); achieves **574 GB/s** (85% peak DRAM bandwidth) at $5000^2$[cite: 5, 6]. |

### Wildfire & Extinguishing Simulation
| Paradigm | Hardware / Cluster | Benchmark Case | Peak Speedup | Key Findings & Bottlenecks |
| :--- | :--- | :---: | :---: | :--- |
| **OpenMP** | UAB Aolin (6 physical cores / 12 HT)[cite: 39] | Test 2 ($8000\times12000$)<br>Test 3 ($512\times512$, 512 teams)[cite: 40] | **1.52x** (6T)<br>**5.93x** (12T)[cite: 40] | Contrasts DRAM-bound regimes (Test 2, 768 MB grid) vs. compute-bound cache-resident regimes (Tests 3 & 4, ~80–83% eff. at 6T)[cite: 41, 42]. |
| **MPI** | UAB Wilma (4 nodes, 40 processes)[cite: 15, 16] | Test 2 ($8000\times12000$)[cite: 16] | **15.58x** (40P)[cite: 16] | Computation scales nearly linearly from $P=10$ (3.6x at 40P); non-shrinking 48 KB halo rows, `MPI_Allreduce`, and 384 MB `MPI_Gather` cap efficiency at 39%[cite: 16, 17, 18]. |
| **CUDA** | NVIDIA GeForce RTX 3080 (68 SMs)[cite: 46] | Test 2 ($8000\times12000$)<br>Test 3 ($512\times512$)<br>Test 4 ($500\times500$, 4k teams)[cite: 46] | **169.1x**<br>**46.7x**<br>**36.1x**[cite: 47] | Bit-exact match across **96/96** configurations; Test 2 reaches **657 GB/s** (89% peak DRAM), while Test 4 is bottlenecked by low-occupancy `k_team_move` (16 blocks, 54% GPU time)[cite: 46, 48, 49, 50]. |

---

## 3. Build & Run Instructions

A root `Makefile` is provided to compile all targets:

```bash
# Build CPU targets (OpenMP & MPI)
make cpu

# Build GPU targets (OpenACC via nvc & CUDA via nvcc)
make gpu

# Example executions
OMP_NUM_THREADS=6 ./01-laplace-2d-jacobi/01-openmp/laplacemp_omp 4000 4000
mpirun -np 12 ./01-laplace-2d-jacobi/02-mpi/laplacemp_mpi 4000 4000
./01-laplace-2d-jacobi/03-openacc-gpu/laplace_acc 5000 5000

OMP_NUM_THREADS=6 ./02-wildfire-extinguisher-sim/01-openmp/extinguishing_omp -f test.txt
mpirun -np 10 ./02-wildfire-extinguisher-sim/02-mpi/extinguishing_mpi -f test.txt
./02-wildfire-extinguisher-sim/03-cuda-gpu/extinguishing_cuda -f test.txt
