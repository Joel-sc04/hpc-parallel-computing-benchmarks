CC      = gcc
MPICC   = mpicc
NVC     = nvc
NVCC    = nvcc

CFLAGS  = -O2 -Wall
OMPFLAG = -fopenmp
ACCFLAG = -acc -gpu -Minfo=accel
LDFLAGS = -lm

.PHONY: all cpu omp mpi gpu clean

all: cpu

cpu: omp mpi

omp:
	$(CC) $(CFLAGS) $(OMPFLAG) 01-laplace-2d-jacobi/01-openmp/laplacemp_omp.c -o 01-laplace-2d-jacobi/01-openmp/laplacemp_omp $(LDFLAGS)
	$(CC) -Ofast $(OMPFLAG) 02-wildfire-extinguisher-sim/01-openmp/extinguishing_omp.c -o 02-wildfire-extinguisher-sim/01-openmp/extinguishing_omp $(LDFLAGS)

mpi:
	$(MPICC) $(CFLAGS) 01-laplace-2d-jacobi/02-mpi/laplacemp_mpi.c -o 01-laplace-2d-jacobi/02-mpi/laplacemp_mpi $(LDFLAGS)
	$(MPICC) $(CFLAGS) 02-wildfire-extinguisher-sim/02-mpi/extinguishing_mpi.c -o 02-wildfire-extinguisher-sim/02-mpi/extinguishing_mpi $(LDFLAGS)

gpu:
	$(NVC) $(CFLAGS) $(ACCFLAG) 01-laplace-2d-jacobi/03-openacc-gpu/laplace_acc.c -o 01-laplace-2d-jacobi/03-openacc-gpu/laplace_acc $(LDFLAGS)
	$(NVCC) -O2 02-wildfire-extinguisher-sim/03-cuda-gpu/extinguishing.cu -o 02-wildfire-extinguisher-sim/03-cuda-gpu/extinguishing_cuda

clean:
	find . -type f -executable -not -path '*/.*' -delete
	rm -f *.o
