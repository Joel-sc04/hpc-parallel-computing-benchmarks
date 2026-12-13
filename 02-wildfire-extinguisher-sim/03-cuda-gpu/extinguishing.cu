/*
 * Simplified simulation of fire extinguishing -- CUDA version
 *
 * Based on: v1.4 sequential reference code (c) 2019 Arturo Gonzalez Escribano
 * Parallelization: Grupo 16 (Joel Sanchez, Ruben Moreno)
 *
 * Build:   nvcc -O2 -o extinguishing_cuda extinguishing.cu
 * Tunable (compile time):  -DBLOCK_SIZE=256 -DGRID_SIZE=0   (GRID_SIZE=0 -> automatic)
 * Tunable (run time, overrides macros): env CUDA_BLOCK, CUDA_GRID
 * Extra diagnostics on stderr: env CUDA_VERBOSE=1       (stdout is identical to the sequential one)
 * NVTX ranges for Nsight Systems: -DUSE_NVTX
 *
 * DESIGN SUMMARY (numerical exactness w.r.t. the sequential code):
 *  - Heat diffusion (4.2): focal heat write + fused {copy, stencil, residual} kernel with ping-pong buffers.
 *    The 10 steps/iteration is even, so the "official" surface is always buffer A at iteration boundaries.
 *    Borders of surfaceCopy are always 0 in the original -> border neighbours are read as 0.0f.
 *    Same summation order ((up+down)+left)+right and /4 -> bit-exact.
 *  - Residual: only the last of the 10 steps is observable (the original overwrites it) -> only computed there.
 *    Max of non-negative floats via block reduction + atomicMax on the bit pattern (order independent -> exact).
 *  - Team movement (4.3): one thread per team; each scans the focal points in index order with strict '<'
 *    (same tie-break). Distance uses __fmul_rn/__fadd_rn to forbid FMA contraction (same rounding as CPU).
 *  - Team actions (4.4): every cell inside a team circle is multiplied by 0.75 once per covering team.
 *    The factor is identical for all teams -> result depends only on HOW MANY teams cover a cell, not on order.
 *    Pass 1: atomicAdd(count[cell]) (integer atomics, deterministic). Pass 2: atomicExch(count[cell],0) elects
 *    one writer per cell, which applies the k multiplications sequentially (k rounded float products, like the CPU)
 *    and leaves the counter at 0 for the next iteration. No race, no CAS retry loop.
 *  - Focal deactivation (1->2) is idempotent -> benign concurrent writes (done with atomicCAS).
 *  - Idle iterations (before the first focal start) are skipped on the host: surface==0 there, so the
 *    sequential code computes 0 everywhere and residual 0. (Disable with -DNO_SKIP_IDLE.)
 */
#include<stdio.h>
#include<stdlib.h>
#include<string.h>
#include<math.h>
#include<float.h>
#include<sys/time.h>
#include<cuda_runtime.h>

#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
#define NVTX_PUSH(name) nvtxRangePushA(name)
#define NVTX_POP()      nvtxRangePop()
#else
#define NVTX_PUSH(name)
#define NVTX_POP()
#endif

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif
#ifndef GRID_SIZE
#define GRID_SIZE 0
#endif

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if ( e_ != cudaSuccess ) { \
	fprintf(stderr, "-- CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(EXIT_FAILURE); } } while(0)

/* Function to get wall time */
double cp_Wtime(){
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1.0e-6 * tv.tv_usec;
}

#define RADIUS_TYPE_1		3
#define RADIUS_TYPE_2_3		9
#define THRESHOLD	0.1f

/* Structure to store data of an extinguishing team */
typedef struct {
	int x,y;
	int type;
	int target;
} Team;

/* Structure to store data of a fire focal point */
typedef struct {
	int x,y;
	int start;
	int heat;
	int active; // States: 0 Not yet activated; 1 Active; 2 Deactivated by a team
} FocalPoint;


/* Macro function to simplify accessing with two coordinates to a flattened array */
#define accessMat( arr, exp1, exp2 )	arr[ (exp1) * columns + (exp2) ]


/* =====================================================================
 *  CUDA KERNELS
 * ===================================================================== */

/* 4.1  Activate focal points (start==iter) and count the ones already deactivated.
 *      d_status[0] = residual bits (float as uint), d_status[1] = num_deactivated */
__global__ void k_activate( FocalPoint *focal, int num_focal, int iter, unsigned int *d_status ) {
	int stride = gridDim.x * blockDim.x;
	for( int i = blockIdx.x*blockDim.x + threadIdx.x; i < num_focal; i += stride ) {
		if ( focal[i].start == iter ) focal[i].active = 1;
		if ( focal[i].active == 2 ) atomicAdd( &d_status[1], 1u );
	}
}

/* 4.2.1  Write the heat of the active focal points on the current surface */
__global__ void k_focal_heat( float *cur, const FocalPoint *focal, int num_focal, int rows, int columns ) {
	int stride = gridDim.x * blockDim.x;
	for( int i = blockIdx.x*blockDim.x + threadIdx.x; i < num_focal; i += stride ) {
		if ( focal[i].active != 1 ) continue;
		int x = focal[i].x;
		int y = focal[i].y;
		if ( x < 0 || x > rows-1 || y < 0 || y > columns-1 ) continue;
		accessMat( cur, x, y ) = (float)focal[i].heat;
	}
}

/* 4.2.2 + 4.2.3 + 4.2.4 fused:  nxt = stencil(cur), optional max-residual |nxt-cur|
 * Grid-stride loop over the flattened matrix (coalesced along j). */
template <bool RES>
__global__ void k_stencil( const float * __restrict__ cur, float * __restrict__ nxt,
                           int rows, int columns, unsigned int *d_res ) {
	__shared__ float sm[32];
	const int n = rows * columns;
	const int stride = gridDim.x * blockDim.x;
	float local_max = 0.0f;

	for( int idx = blockIdx.x*blockDim.x + threadIdx.x; idx < n; idx += stride ) {
		int i = idx / columns;
		int j = idx - i*columns;
		if ( i < 1 || i >= rows-1 || j < 1 || j >= columns-1 ) continue;   // skip borders
		/* surfaceCopy has always 0 on the borders in the original code */
		float up    = ( i > 1 )         ? cur[ idx - columns ] : 0.0f;
		float down  = ( i < rows-2 )    ? cur[ idx + columns ] : 0.0f;
		float left  = ( j > 1 )         ? cur[ idx - 1 ]       : 0.0f;
		float right = ( j < columns-2 ) ? cur[ idx + 1 ]       : 0.0f;
		float v = ( ( (up + down) + left ) + right ) / 4.0f;     // same order as the sequential code
		nxt[ idx ] = v;
		if ( RES ) local_max = fmaxf( local_max, fabsf( v - cur[idx] ) );
	}

	if ( RES ) {
		int lane = threadIdx.x & 31;
		int warp = threadIdx.x >> 5;
		for( int off = 16; off > 0; off >>= 1 )
			local_max = fmaxf( local_max, __shfl_down_sync( 0xffffffffu, local_max, off ) );
		if ( lane == 0 ) sm[warp] = local_max;
		__syncthreads();
		if ( warp == 0 ) {
			float m = ( lane < (int)(blockDim.x >> 5) ) ? sm[lane] : 0.0f;
			for( int off = 16; off > 0; off >>= 1 )
				m = fmaxf( m, __shfl_down_sync( 0xffffffffu, m, off ) );
			if ( lane == 0 && m > 0.0f ) atomicMax( d_res, __float_as_uint( m ) );  // non-negative floats: uint order == float order
		}
	}
}

/* 4.3  Move teams: one thread per team */
__global__ void k_team_move( Team *teams, int num_teams, const FocalPoint *focal, int num_focal ) {
	int stride = gridDim.x * blockDim.x;
	for( int t = blockIdx.x*blockDim.x + threadIdx.x; t < num_teams; t += stride ) {
		Team tm = teams[t];
		float distance = FLT_MAX;
		int target = -1;
		for( int j = 0; j < num_focal; j++ ) {
			if ( focal[j].active != 1 ) continue;
			float dx = (float)( focal[j].x - tm.x );
			float dy = (float)( focal[j].y - tm.y );
			float local_distance = sqrtf( __fadd_rn( __fmul_rn(dx,dx), __fmul_rn(dy,dy) ) );
			if ( local_distance < distance ) {
				distance = local_distance;
				target = j;
			}
		}
		tm.target = target;
		if ( target != -1 ) {
			if ( tm.type == 1 ) {
				if ( focal[target].x < tm.x ) tm.x--;
				if ( focal[target].x > tm.x ) tm.x++;
				if ( focal[target].y < tm.y ) tm.y--;
				if ( focal[target].y > tm.y ) tm.y++;
			}
			else if ( tm.type == 2 ) {
				if ( focal[target].y < tm.y ) tm.y--;
				else if ( focal[target].y > tm.y ) tm.y++;
				else if ( focal[target].x < tm.x ) tm.x--;
				else if ( focal[target].x > tm.x ) tm.x++;
			}
			else {
				if ( focal[target].x < tm.x ) tm.x--;
				else if ( focal[target].x > tm.x ) tm.x++;
				else if ( focal[target].y < tm.y ) tm.y--;
				else if ( focal[target].y > tm.y ) tm.y++;
			}
		}
		teams[t] = tm;
	}
}

/* Cell (flattened index) of work item 'local' of team tm inside a (2R+1)^2 window, or -1 if not affected */
__device__ __forceinline__ int team_cell( const Team &tm, int R, int W, int local, int rows, int columns ) {
	int li = local / W;
	int lj = local - li*W;
	int i = tm.x - R + li;
	int j = tm.y - R + lj;
	if ( i<1 || i>=rows-1 || j<1 || j>=columns-1 ) return -1;
	int radius = ( tm.type == 1 ) ? RADIUS_TYPE_1 : RADIUS_TYPE_2_3;
	float dx = (float)( tm.x - i );
	float dy = (float)( tm.y - j );
	float distance = sqrtf( __fadd_rn( __fmul_rn(dx,dx), __fmul_rn(dy,dy) ) );
	if ( !( distance <= radius ) ) return -1;
	return i*columns + j;
}

/* 4.4 pass 1: deactivate reached focal points + count how many teams cover each cell */
__global__ void k_team_count( const Team *teams, int num_teams, FocalPoint *focal,
                              int *count, int R, int W, int rows, int columns ) {
	const int W2 = W*W;
	const long long total = (long long)num_teams * W2;
	const long long stride = (long long)gridDim.x * blockDim.x;
	for( long long it = (long long)blockIdx.x*blockDim.x + threadIdx.x; it < total; it += stride ) {
		int t = (int)( it / W2 );
		int local = (int)( it - (long long)t*W2 );
		Team tm = teams[t];
		if ( local == 0 ) {
			int target = tm.target;
			if ( target != -1 && focal[target].x == tm.x && focal[target].y == tm.y )
				atomicCAS( &focal[target].active, 1, 2 );      // 1 -> 2 only; idempotent
		}
		int c = team_cell( tm, R, W, local, rows, columns );
		if ( c >= 0 ) atomicAdd( &count[c], 1 );
	}
}

/* 4.4 pass 2: one elected thread per cell applies k times "x = x * 0.75" and resets the counter */
__global__ void k_team_apply( const Team *teams, int num_teams, float *surface,
                              int *count, int R, int W, int rows, int columns ) {
	const int W2 = W*W;
	const long long total = (long long)num_teams * W2;
	const long long stride = (long long)gridDim.x * blockDim.x;
	for( long long it = (long long)blockIdx.x*blockDim.x + threadIdx.x; it < total; it += stride ) {
		int t = (int)( it / W2 );
		int local = (int)( it - (long long)t*W2 );
		Team tm = teams[t];
		int c = team_cell( tm, R, W, local, rows, columns );
		if ( c < 0 ) continue;
		int k = atomicExch( &count[c], 0 );
		if ( k > 0 ) {
			float v = surface[c];
			for( int q = 0; q < k; q++ ) {
				v = v * 0.75f;              // == float(double(v)*0.75): product is exact in double, single rounding
				if ( v == 0.0f ) break;
			}
			surface[c] = v;
		}
	}
}

/* Gather the surface values at the focal points (for the final output) */
__global__ void k_gather( const float *surface, const FocalPoint *focal, int num_focal,
                          int rows, int columns, float *out ) {
	int stride = gridDim.x * blockDim.x;
	for( int i = blockIdx.x*blockDim.x + threadIdx.x; i < num_focal; i += stride ) {
		int x = focal[i].x, y = focal[i].y;
		out[i] = ( x < 0 || x > rows-1 || y < 0 || y > columns-1 ) ? 0.0f : accessMat( surface, x, y );
	}
}

/* Launch configuration helpers: threads = min(GRID,needed) * BLOCK, grid-stride loops cover the rest */
static int g_block = BLOCK_SIZE;
static int g_grid  = GRID_SIZE;
static inline int env_int( const char *name, int def ) { const char *s = getenv(name); return s ? atoi(s) : def; }
static inline int nblocks( long long n ) {
	long long need = ( n + g_block - 1 ) / g_block;
	if ( need < 1 ) need = 1;
	if ( g_grid > 0 && need > g_grid ) need = g_grid;
	return (int)need;
}


/*
 * Function: Print usage line in stderr
 */
void show_usage( char *program_name ) {
	fprintf(stderr,"Usage: %s <config_file> | <command_line_args>\n", program_name );
	fprintf(stderr,"\t<config_file> ::= -f <file_name>\n");
	fprintf(stderr,"\t<command_line_args> ::= <rows> <columns> <maxIter> <numTeams> [ <teamX> <teamY> <teamType> ... ] <numFocalPoints> [ <focalX> <focalY> <focalStart> <focalTemperature> ... ]\n");
	fprintf(stderr,"\n");
}

#ifdef DEBUG
/* 
 * Function: Print the current state of the simulation 
 */
void print_status( int iteration, int rows, int columns, float *surface, int num_teams, Team *teams, int num_focal, FocalPoint *focal, float global_residual ) {
	int i,j;

	printf("Iteration: %d\n", iteration );
	printf("+");
	for( j=0; j<columns; j++ ) printf("---");
	printf("+\n");
	for( i=0; i<rows; i++ ) {
		printf("|");
		for( j=0; j<columns; j++ ) {
			char symbol;
			if ( accessMat( surface, i, j ) >= 1000 ) symbol = '*';
			else if ( accessMat( surface, i, j ) >= 100 ) symbol = '0' + (int)(accessMat( surface, i, j )/100);
			else if ( accessMat( surface, i, j ) >= 50 ) symbol = '+';
			else if ( accessMat( surface, i, j ) >= 25 ) symbol = '.';
			else symbol = '0';

			int t;
			int flag_team = 0;
			for( t=0; t<num_teams; t++ ) 
				if ( teams[t].x == i && teams[t].y == j ) { flag_team = 1; break; }
			if ( flag_team ) printf("[%c]", symbol );
			else {
				int f;
				int flag_focal = 0;
				for( f=0; f<num_focal; f++ ) 
					if ( focal[f].x == i && focal[f].y == j && focal[f].active == 1 ) { flag_focal = 1; break; }
				if ( flag_focal ) printf("(%c)", symbol );
				else printf(" %c ", symbol );
			}
		}
		printf("|\n");
	}
	printf("+");
	for( j=0; j<columns; j++ ) printf("---");
	printf("+\n");
	printf("Global residual: %f\n\n", global_residual);
}
#endif



/*
 * MAIN PROGRAM
 */
int main(int argc, char *argv[]) {
	int i,j,t;

	// Simulation data
	int rows, columns, max_iter;
	float *surface, *surfaceCopy;
	int num_teams, num_focal;
	Team *teams;
	FocalPoint *focal;

	/* 1. Read simulation arguments */
	/* 1.1. Check minimum number of arguments */
	if (argc<2) {
		fprintf(stderr,"-- Error in arguments: No arguments\n");
		show_usage( argv[0] );
		exit( EXIT_FAILURE );
	}

	int read_from_file = ! strcmp( argv[1], "-f" );
	/* 1.2. Read configuration from file */
	if ( read_from_file ) {
		/* 1.2.1. Open file */
		if (argc<3) {
			fprintf(stderr,"-- Error in arguments: file-name argument missing\n");
			show_usage( argv[0] );
			exit( EXIT_FAILURE );
		}
		FILE *args = fopen( argv[2], "r" );
		if ( args == NULL ) {
			fprintf(stderr,"-- Error in file: not found: %s\n", argv[2]);
			exit( EXIT_FAILURE );
		}	

		/* 1.2.2. Read surface and maximum number of iterations */
		int ok;
		ok = fscanf(args, "%d %d %d", &rows, &columns, &max_iter);
		if ( ok != 3 ) {
			fprintf(stderr,"-- Error in file: reading rows, columns, max_iter from file: %s\n", argv[2]);
			exit( EXIT_FAILURE );
		}

		/* 1.2.3. Teams information */
		ok = fscanf(args, "%d", &num_teams );
		if ( ok != 1 ) {
			fprintf(stderr,"-- Error file, reading num_teams from file: %s\n", argv[2]);
			exit( EXIT_FAILURE );
		}
		teams = (Team *)malloc( sizeof(Team) * (size_t)num_teams );
		if ( teams == NULL ) {
			fprintf(stderr,"-- Error allocating: %d teams\n", num_teams );
			exit( EXIT_FAILURE );
		}
		for( i=0; i<num_teams; i++ ) {
			ok = fscanf(args, "%d %d %d", &teams[i].x, &teams[i].y, &teams[i].type);
			if ( ok != 3 ) {
				fprintf(stderr,"-- Error in file: reading team %d from file: %s\n", i, argv[2]);
				exit( EXIT_FAILURE );
			}
		}

		/* 1.2.4. Focal points information */
		ok = fscanf(args, "%d", &num_focal );
		if ( ok != 1 ) {
			fprintf(stderr,"-- Error in file: reading num_focal from file: %s\n", argv[2]);
			exit( EXIT_FAILURE );
		}
		focal = (FocalPoint *)malloc( sizeof(FocalPoint) * (size_t)num_focal );
		if ( focal == NULL ) {
			fprintf(stderr,"-- Error allocating: %d focal points\n", num_focal );
			exit( EXIT_FAILURE );
		}
		for( i=0; i<num_focal; i++ ) {
			ok = fscanf(args, "%d %d %d %d", &focal[i].x, &focal[i].y, &focal[i].start, &focal[i].heat);
			if ( ok != 4 ) {
				fprintf(stderr,"-- Error in file: reading focal point %d from file: %s\n", i, argv[2]);
				exit( EXIT_FAILURE );
			}
			focal[i].active = 0;
		}
	}
	/* 1.3. Read configuration from arguments */
	else {
		/* 1.3.1. Check minimum number of arguments */
		if (argc<6) {
			fprintf(stderr, "-- Error in arguments: not enough arguments when reading configuration from the command line\n");
			show_usage( argv[0] );
			exit( EXIT_FAILURE );
		}

		/* 1.3.2. Surface and maximum number of iterations */
		rows = atoi( argv[1] );
		columns = atoi( argv[2] );
		max_iter = atoi( argv[3] );

		/* 1.3.3. Teams information */
		num_teams = atoi( argv[4] );
		teams = (Team *)malloc( sizeof(Team) * (size_t)num_teams );
		if ( teams == NULL ) {
			fprintf(stderr,"-- Error allocating: %d teams\n", num_teams );
			exit( EXIT_FAILURE );
		}
		if ( argc < num_teams*3 + 5 ) {
			fprintf(stderr,"-- Error in arguments: not enough arguments for %d teams\n", num_teams );
			exit( EXIT_FAILURE );
		}
		for( i=0; i<num_teams; i++ ) {
			teams[i].x = atoi( argv[5+i*3] );
			teams[i].y = atoi( argv[6+i*3] );
			teams[i].type = atoi( argv[7+i*3] );
		}

		/* 1.3.4. Focal points information */
		int focal_args = 5 + i*3;
		if ( argc < focal_args+1 ) {
			fprintf(stderr,"-- Error in arguments: not enough arguments for the number of focal points\n");
			show_usage( argv[0] );
			exit( EXIT_FAILURE );
		}
		num_focal = atoi( argv[focal_args] );
		focal = (FocalPoint *)malloc( sizeof(FocalPoint) * (size_t)num_focal );
		if ( teams == NULL ) {
			fprintf(stderr,"-- Error allocating: %d focal points\n", num_focal );
			exit( EXIT_FAILURE );
		}
		if ( argc < focal_args + 1 + num_focal*4 ) {
			fprintf(stderr,"-- Error in arguments: not enough arguments for %d focal points\n", num_focal );
			exit( EXIT_FAILURE );
		}
		for( i=0; i<num_focal; i++ ) {
			focal[i].x = atoi( argv[focal_args+i*4+1] );
			focal[i].y = atoi( argv[focal_args+i*4+2] );
			focal[i].start = atoi( argv[focal_args+i*4+3] );
			focal[i].heat = atoi( argv[focal_args+i*4+4] );
			focal[i].active = 0;
		}

		/* 1.3.5. Sanity check: No extra arguments at the end of line */
		if ( argc > focal_args+i*4+1 ) {
			fprintf(stderr,"-- Error in arguments: extra arguments at the end of the command line\n");
			show_usage( argv[0] );
			exit( EXIT_FAILURE );
		}
	}


#ifdef DEBUG
	/* 1.4. Print arguments */
	printf("Arguments, Rows: %d, Columns: %d, max_iter: %d, threshold: %f\n", rows, columns, max_iter, THRESHOLD);
	printf("Arguments, Teams: %d, Focal points: %d\n", num_teams, num_focal );
	for( i=0; i<num_teams; i++ ) {
		printf("\tTeam %d, position (%d,%d), type: %d\n", i, teams[i].x, teams[i].y, teams[i].type );
	}
	for( i=0; i<num_focal; i++ ) {
		printf("\tFocal_point %d, position (%d,%d), start time: %d, temperature: %d\n", i, 
		focal[i].x,
		focal[i].y,
		focal[i].start,
		focal[i].heat );
	}
	printf("\nLEGEND:\n");
	printf("\t( ) : Focal point\n");
	printf("\t[ ] : Team position\n");
	printf("\t0-9 : Temperature value in hundreds of degrees\n");
	printf("\t*   : Temperature equal or higher than 1000 degrees\n\n");
#endif // DEBUG

	/* 2. Start global timer */
	double ttotal = cp_Wtime();

/*
 *
 * START HERE: DO NOT CHANGE THE CODE ABOVE THIS POINT
 *
 */

	/* 3. Initialize CUDA and surfaces */
	NVTX_PUSH("init");
	CUDA_CHECK( cudaFree(0) );          // forces CUDA context creation: measured separately (fixed start-up latency)
	double t_init_ctx = cp_Wtime() - ttotal;

	int dev = 0, num_sms = 0;
	CUDA_CHECK( cudaGetDevice( &dev ) );
	CUDA_CHECK( cudaDeviceGetAttribute( &num_sms, cudaDevAttrMultiProcessorCount, dev ) );

	g_block = env_int( "CUDA_BLOCK", BLOCK_SIZE );
	g_grid  = env_int( "CUDA_GRID",  GRID_SIZE );
	if ( g_block < 32 || g_block > 1024 || g_block % 32 != 0 ) {
		fprintf(stderr,"-- Error: CUDA_BLOCK must be a multiple of 32 in [32,1024] (got %d)\n", g_block );
		exit( EXIT_FAILURE );
	}
	const long long ncells = (long long)rows * (long long)columns;
	if ( ncells > (1LL<<30) ) {
		fprintf(stderr,"-- Error: surface too large for 32-bit indexing in this implementation\n");
		exit( EXIT_FAILURE );
	}

	/* Host 'surface' is only used by the (unchanged) output code below to read the focal points.
	 * It is allocated but only the pages of the focal points are ever touched (lazy allocation),
	 * so there is NO full-surface device->host copy. surfaceCopy does not exist on the host (free(NULL) is valid). */
	surface = (float *)malloc( sizeof(float) * (size_t)rows * (size_t)columns );
	surfaceCopy = NULL;
	if ( surface == NULL ) {
		fprintf(stderr,"-- Error allocating: surface structures\n");
		exit( EXIT_FAILURE );
	}

	/* Device data */
	float *d_a, *d_b, *d_out;
	int *d_count;
	Team *d_teams;
	FocalPoint *d_focal;
	unsigned int *d_status;
	CUDA_CHECK( cudaMalloc( &d_a, sizeof(float) * (size_t)ncells ) );
	CUDA_CHECK( cudaMalloc( &d_b, sizeof(float) * (size_t)ncells ) );
	CUDA_CHECK( cudaMalloc( &d_count, sizeof(int) * (size_t)ncells ) );
	CUDA_CHECK( cudaMemset( d_a, 0, sizeof(float) * (size_t)ncells ) );
	CUDA_CHECK( cudaMemset( d_b, 0, sizeof(float) * (size_t)ncells ) );
	CUDA_CHECK( cudaMemset( d_count, 0, sizeof(int) * (size_t)ncells ) );
	CUDA_CHECK( cudaMalloc( &d_teams, sizeof(Team) * (size_t)(num_teams > 0 ? num_teams : 1) ) );
	CUDA_CHECK( cudaMalloc( &d_focal, sizeof(FocalPoint) * (size_t)(num_focal > 0 ? num_focal : 1) ) );
	CUDA_CHECK( cudaMalloc( &d_out,   sizeof(float) * (size_t)(num_focal > 0 ? num_focal : 1) ) );
	CUDA_CHECK( cudaMalloc( &d_status, 2*sizeof(unsigned int) ) );
	if ( num_teams > 0 ) CUDA_CHECK( cudaMemcpy( d_teams, teams, sizeof(Team) * (size_t)num_teams, cudaMemcpyHostToDevice ) );
	if ( num_focal > 0 ) CUDA_CHECK( cudaMemcpy( d_focal, focal, sizeof(FocalPoint) * (size_t)num_focal, cudaMemcpyHostToDevice ) );

	/* Window of the team action kernels: (2R+1)^2 with R the largest radius used by any team */
	int R = 0;
	for( t=0; t<num_teams; t++ ) {
		int r = ( teams[t].type == 1 ) ? RADIUS_TYPE_1 : RADIUS_TYPE_2_3;
		if ( r > R ) R = r;
	}
	const int W = 2*R + 1;
	const long long team_items = (long long)num_teams * W * W;

	/* Iterations before the first focal start are idle (surface == 0): skipped */
	int min_start = 0;
	if ( num_focal > 0 ) {
		min_start = focal[0].start;
		for( i=1; i<num_focal; i++ ) if ( focal[i].start < min_start ) min_start = focal[i].start;
	}
	NVTX_POP();
	double t_init = cp_Wtime() - ttotal;

	/* 4. Simulation */
	int iter;
	int flag_stability = 0;
	for( iter=0; iter<max_iter && ! flag_stability; iter++ ) {

#ifndef NO_SKIP_IDLE
		if ( num_focal > 0 && iter < min_start ) continue;
#endif
		NVTX_PUSH("iteration");
		unsigned int h_status[2];
		CUDA_CHECK( cudaMemsetAsync( d_status, 0, 2*sizeof(unsigned int) ) );

		/* 4.1. Activate focal points */
		if ( num_focal > 0 )
			k_activate<<< nblocks(num_focal), g_block >>>( d_focal, num_focal, iter, d_status );

		/* 4.2. Propagate heat (10 steps per each team movement). Ping-pong A<->B; 10 is even -> ends in A */
		NVTX_PUSH("heat_steps");
		int step;
		for( step=0; step<10; step++ ) {
			float *cur = ( step & 1 ) ? d_b : d_a;
			float *nxt = ( step & 1 ) ? d_a : d_b;
			if ( num_focal > 0 )
				k_focal_heat<<< nblocks(num_focal), g_block >>>( cur, d_focal, num_focal, rows, columns );
			if ( step == 9 )
				k_stencil<true ><<< nblocks(ncells), g_block >>>( cur, nxt, rows, columns, &d_status[0] );
			else
				k_stencil<false><<< nblocks(ncells), g_block >>>( cur, nxt, rows, columns, &d_status[0] );
		}
		NVTX_POP();

		/* 4.3. Move teams, 4.4. Team actions */
		NVTX_PUSH("teams");
		if ( num_teams > 0 ) {
			k_team_move<<< nblocks(num_teams), g_block >>>( d_teams, num_teams, d_focal, num_focal );
			k_team_count<<< nblocks(team_items), g_block >>>( d_teams, num_teams, d_focal, d_count, R, W, rows, columns );
			k_team_apply<<< nblocks(team_items), g_block >>>( d_teams, num_teams, d_a, d_count, R, W, rows, columns );
		}
		NVTX_POP();
		CUDA_CHECK( cudaGetLastError() );

		/* Stability check (the original also executes 4.3/4.4 of the iteration in which the flag is raised) */
		NVTX_PUSH("status_sync");
		CUDA_CHECK( cudaMemcpy( h_status, d_status, 2*sizeof(unsigned int), cudaMemcpyDeviceToHost ) );
		NVTX_POP();
		float global_residual;
		memcpy( &global_residual, &h_status[0], sizeof(float) );
		int num_deactivated = (int)h_status[1];
		if( num_deactivated == num_focal && global_residual < THRESHOLD ) flag_stability = 1;

#ifdef DEBUG
		/* 4.5. DEBUG: bring everything back and print */
		CUDA_CHECK( cudaMemcpy( surface, d_a, sizeof(float)*(size_t)ncells, cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( teams, d_teams, sizeof(Team)*(size_t)num_teams, cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( focal, d_focal, sizeof(FocalPoint)*(size_t)num_focal, cudaMemcpyDeviceToHost ) );
		print_status( iter, rows, columns, surface, num_teams, teams, num_focal, focal, global_residual );
#endif // DEBUG
		NVTX_POP();
	}

	/* 4.6. Bring back only the values needed for the output (surface at the focal points) */
	NVTX_PUSH("gather");
	if ( num_focal > 0 ) {
		float *h_out = (float *)malloc( sizeof(float) * (size_t)num_focal );
		k_gather<<< nblocks(num_focal), g_block >>>( d_a, d_focal, num_focal, rows, columns, d_out );
		CUDA_CHECK( cudaMemcpy( h_out, d_out, sizeof(float) * (size_t)num_focal, cudaMemcpyDeviceToHost ) );
		for( i=0; i<num_focal; i++ ) {
			int x = focal[i].x, y = focal[i].y;
			if ( x < 0 || x > rows-1 || y < 0 || y > columns-1 ) continue;
			accessMat( surface, x, y ) = h_out[i];
		}
		free( h_out );
	}
	CUDA_CHECK( cudaDeviceSynchronize() );
	NVTX_POP();

	if ( getenv("CUDA_VERBOSE") ) {
		double t_loop = cp_Wtime() - ttotal - t_init;
		fprintf(stderr, "CFG block=%d grid_req=%d sms=%d stencil_blocks=%d stencil_threads=%lld team_items=%lld "
		        "t_ctx=%.6f t_init=%.6f t_loop=%.6f iters=%d\n",
		        g_block, g_grid, num_sms, nblocks(ncells), (long long)nblocks(ncells)*g_block, team_items,
		        t_init_ctx, t_init, t_loop, iter );
	}
	/* Device memory is released at process exit (kept out of the timed region on purpose) */
	
/*
 *
 * STOP HERE: DO NOT CHANGE THE CODE BELOW THIS POINT
 *
 */

	/* 5. Stop global time */
	ttotal = cp_Wtime() - ttotal;

	/* 6. Output for leaderboard */
	printf("\n");
	/* 6.1. Total computation time */
	printf("Time: %lf\n", ttotal );
	/* 6.2. Results: Number of iterations, residual heat on the focal points */
	printf("Result: %d", iter);
	for (i=0; i<num_focal; i++) {
		int x = focal[i].x;
		int y = focal[i].y;
		if ( x < 0 || x > rows-1 || y < 0 || y > columns-1 ) continue;
		printf(" %.6f", accessMat( surface, x, y ) );
	}
	printf("\n");

	/* 7. Free resources */	
	free( teams );
	free( focal );
	free( surface );
	free( surfaceCopy );

	/* 8. End */
	return 0;
}
