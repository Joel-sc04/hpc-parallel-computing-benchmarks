/*
 * Simplified simulation of fire extinguishing
 *
 * v1.4
 *
 * Sequential reference code.
 *
 * (c) 2019 Arturo Gonzalez Escribano
 */
#include<stdio.h>
#include<stdlib.h>
#include<string.h>
#include<math.h>
#include<float.h>
#include<sys/time.h>
#include<mpi.h>   /* only change allowed outside START/STOP HERE */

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
	/* 
	 * You don't need to optimize this function, it is only for pretty printing and debugging purposes.
	 * It is not compiled in the production versions of the program.
	 * Thus, it is never used when measuring times in the leaderboard
	 */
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

	/* ------------------------------------------------------------------
	 * MPI version: the surface is split by rows, one block per process,
	 * and every block has 2 extra "halo" rows with copies of the rows of
	 * the neighbours. Notes written by us to remember why we did things.
	 * ------------------------------------------------------------------ */

	/* 3. Start MPI and compute which rows are mine */
	int rank, nprocs;
	MPI_Init( &argc, &argv );
	MPI_Comm_rank( MPI_COMM_WORLD, &rank );
	MPI_Comm_size( MPI_COMM_WORLD, &nprocs );

	/* Variables to measure the communication (printed to stderr at the end) */
	double t_exch = 0.0, t_coll = 0.0, t_gath = 0.0, t0;
	double t_begin = MPI_Wtime();

	/* The number of rows must be divisible by the number of processes */
	if ( rows % nprocs != 0 ) {
		if ( rank == 0 )
			fprintf(stderr, "-- Error: %d processes do not divide the %d rows of the surface\n", nprocs, rows );
		MPI_Abort( MPI_COMM_WORLD, EXIT_FAILURE );
	}
	int my_rows = rows / nprocs;          /* rows that I own */
	int first   = rank * my_rows;         /* first global row that I own */
	int last    = first + my_rows - 1;    /* last global row that I own */

	/* Global row g is local row g-first+1 (local rows 0 and my_rows+1 are the halos) */
	#define LROW(g) ((g) - first + 1)

	/* Neighbours (MPI_PROC_NULL: the call does nothing on that side) */
	int up   = ( rank == 0 )          ? MPI_PROC_NULL : rank - 1;
	int down = ( rank == nprocs - 1 ) ? MPI_PROC_NULL : rank + 1;

	/* Interior rows (global numbers) that I really update with the stencil.
	 * The global border rows 0 and rows-1 are never updated. */
	int row_ini = ( first < 1 )       ? 1        : first;
	int row_end = ( last > rows - 2 ) ? rows - 2 : last;

	/* 4. Initialize local surfaces: (my_rows + 2) x columns, everything to 0 */
	size_t local_size = (size_t)( my_rows + 2 ) * (size_t)columns;
	surface     = (float *)malloc( sizeof(float) * local_size );
	surfaceCopy = (float *)malloc( sizeof(float) * local_size );
	if ( surface == NULL || surfaceCopy == NULL ) {
		fprintf(stderr,"-- Error allocating: surface structures\n");
		MPI_Abort( MPI_COMM_WORLD, EXIT_FAILURE );
	}
	for( i=0; i<my_rows+2; i++ )
		for( j=0; j<columns; j++ ) {
			accessMat( surface, i, j ) = 0.0;
			accessMat( surfaceCopy, i, j ) = 0.0;
		}

	/* 5. Simulation */
	int iter;
	int flag_stability = 0;
	int first_activation = 0;
	for( iter=0; iter<max_iter && ! flag_stability; iter++ ) {

		/* 5.1. Activate focal points (every process does the same, no messages needed) */
		int num_deactivated = 0;
		for( i=0; i<num_focal; i++ ) {
			if ( focal[i].start == iter ) {
				focal[i].active = 1;
				if ( ! first_activation ) first_activation = 1;
			}
			// Count focal points already deactivated by a team
			if ( focal[i].active == 2 ) num_deactivated++;
		}

		/* 5.2. Propagate heat (10 steps per each team movement) */
		float local_residual = 0.0f;
		float global_residual = 0.0f;
		int step;
		for( step=0; step<10; step++ )	{
			/* 5.2.1. Update heat on active focal points, ONLY if the row is mine */
			for( i=0; i<num_focal; i++ ) {
				if ( focal[i].active != 1 ) continue;
				int x = focal[i].x;
				int y = focal[i].y;
				if ( x < 0 || x > rows-1 || y < 0 || y > columns-1 ) continue;
				if ( x < first || x > last ) continue;
				accessMat( surface, LROW(x), y ) = focal[i].heat;
			}

			/* 5.2.2. Copy my interior cells in the ancillary structure (skip borders).
			 * It is done AFTER the focal heat, so the rows that we send already have it.
			 * The border rows/columns of the copy stay 0 forever, like in the sequential code. */
			for( i=row_ini; i<=row_end; i++ )
				for( j=1; j<columns-1; j++ )
					accessMat( surfaceCopy, LROW(i), j ) = accessMat( surface, LROW(i), j );

			/* 5.2.3. Halo exchange, in EVERY heat step. The stencil reads only surfaceCopy,
			 * so the halo rows live in surfaceCopy.
			 * 1) my first row goes up, my bottom halo comes from below
			 * 2) my last row goes down, my top halo comes from above */
			t0 = MPI_Wtime();
			MPI_Sendrecv( &accessMat( surfaceCopy, 1, 0 ),         columns, MPI_FLOAT, up,   0,
			              &accessMat( surfaceCopy, my_rows+1, 0 ), columns, MPI_FLOAT, down, 0,
			              MPI_COMM_WORLD, MPI_STATUS_IGNORE );
			MPI_Sendrecv( &accessMat( surfaceCopy, my_rows, 0 ),   columns, MPI_FLOAT, down, 1,
			              &accessMat( surfaceCopy, 0, 0 ),         columns, MPI_FLOAT, up,   1,
			              MPI_COMM_WORLD, MPI_STATUS_IGNORE );
			t_exch += MPI_Wtime() - t0;

			/* 5.2.4. Update surface values (skip borders) */
			for( i=row_ini; i<=row_end; i++ )
				for( j=1; j<columns-1; j++ )
					accessMat( surface, LROW(i), j ) = ( 
						accessMat( surfaceCopy, LROW(i)-1, j ) +
						accessMat( surfaceCopy, LROW(i)+1, j ) +
						accessMat( surfaceCopy, LROW(i), j-1 ) +
						accessMat( surfaceCopy, LROW(i), j+1 ) ) / 4;

			/* 5.2.5. Local maximum residual of my rows. Only the 10th step matters
			 * (in the sequential code the residual is reset in every step). */
			if ( step == 9 ) {
				local_residual = 0.0f;
				for( i=row_ini; i<=row_end; i++ )
					for( j=1; j<columns-1; j++ ) 
						if ( fabs( accessMat( surface, LROW(i), j ) - accessMat( surfaceCopy, LROW(i), j ) ) > local_residual ) {
							local_residual = fabs( accessMat( surface, LROW(i), j ) - accessMat( surfaceCopy, LROW(i), j ) );
						}
			}
		}

		/* 5.2.6. Global residual = maximum of all processes, known by EVERY process,
		 * so all of them take the same stop decision. */
		t0 = MPI_Wtime();
		MPI_Allreduce( &local_residual, &global_residual, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD );
		t_coll += MPI_Wtime() - t0;

		/* If the global residual is lower than THRESHOLD, we have reached enough stability, stop simulation at the end of this iteration */
		if( num_deactivated == num_focal && global_residual < THRESHOLD ) flag_stability = 1;

		/* 5.3. Move teams (replicated: every process moves all the teams) */
		for( t=0; t<num_teams; t++ ) {
			/* 5.3.1. Choose nearest focal point */
			float distance = FLT_MAX;
			int target = -1;
			for( j=0; j<num_focal; j++ ) {
				if ( focal[j].active != 1 ) continue; // Skip non-active focal points
				float dx = focal[j].x - teams[t].x;
				float dy = focal[j].y - teams[t].y;
				float local_distance = sqrtf( dx*dx + dy*dy );
				if ( local_distance < distance ) {
					distance = local_distance;
					target = j;
				}
			}
			/* 5.3.2. Annotate target for the next stage */
			teams[t].target = target;

			/* 5.3.3. No active focal point to choose, no movement */
			if ( target == -1 ) continue; 

			/* 5.3.4. Move in the focal point direction */
			if ( teams[t].type == 1 ) { 
				// Type 1: Can move in diagonal
				if ( focal[target].x < teams[t].x ) teams[t].x--;
				if ( focal[target].x > teams[t].x ) teams[t].x++;
				if ( focal[target].y < teams[t].y ) teams[t].y--;
				if ( focal[target].y > teams[t].y ) teams[t].y++;
			}
			else if ( teams[t].type == 2 ) { 
				// Type 2: First in horizontal direction, then in vertical direction
				if ( focal[target].y < teams[t].y ) teams[t].y--;
				else if ( focal[target].y > teams[t].y ) teams[t].y++;
				else if ( focal[target].x < teams[t].x ) teams[t].x--;
				else if ( focal[target].x > teams[t].x ) teams[t].x++;
			}
			else {
				// Type 3: First in vertical direction, then in horizontal direction
				if ( focal[target].x < teams[t].x ) teams[t].x--;
				else if ( focal[target].x > teams[t].x ) teams[t].x++;
				else if ( focal[target].y < teams[t].y ) teams[t].y--;
				else if ( focal[target].y > teams[t].y ) teams[t].y++;
			}
		}

		/* 5.4. Team actions */
		for( t=0; t<num_teams; t++ ) {
			/* 5.4.1. Deactivate the target focal point when it is reached (replicated) */
			int target = teams[t].target;
			if ( target != -1 && focal[target].x == teams[t].x && focal[target].y == teams[t].y 
				&& focal[target].active == 1 )
				focal[target].active = 2;

			/* 5.4.2. Reduce heat in a circle around the team, ONLY in my rows */
			int radius;
			// Influence area of fixed radius depending on type
			if ( teams[t].type == 1 ) radius = RADIUS_TYPE_1;
			else radius = RADIUS_TYPE_2_3;
			int i_ini = teams[t].x - radius;
			int i_end = teams[t].x + radius;
			if ( i_ini < first ) i_ini = first;   /* clip the circle to my rows */
			if ( i_end > last )  i_end = last;
			for( i=i_ini; i<=i_end; i++ ) {
				for( j=teams[t].y-radius; j<=teams[t].y+radius; j++ ) {
					if ( i<1 || i>=rows-1 || j<1 || j>=columns-1 ) continue; // Out of the heated surface
					float dx = teams[t].x - i;
					float dy = teams[t].y - j;
					float distance = sqrtf( dx*dx + dy*dy );
					if ( distance <= radius ) {
						accessMat( surface, LROW(i), j ) = accessMat( surface, LROW(i), j ) * ( 1 - 0.25 ); // Team efficiency factor
					}
				}
			}
		}
	}

	/* 6. Collect the result in process 0 */
	float *fullSurface = NULL;
	if ( rank == 0 ) {
		fullSurface = (float *)malloc( sizeof(float) * (size_t)rows * (size_t)columns );
		if ( fullSurface == NULL ) {
			fprintf(stderr,"-- Error allocating: full surface in process 0\n");
			MPI_Abort( MPI_COMM_WORLD, EXIT_FAILURE );
		}
	}
	t0 = MPI_Wtime();
	/* Send buffer starts at local row 1 (skip the top halo). The receive count is
	 * what comes from ONE process (my_rows*columns), not the total. */
	MPI_Gather( &accessMat( surface, 1, 0 ), my_rows*columns, MPI_FLOAT,
	            fullSurface,                 my_rows*columns, MPI_FLOAT,
	            0, MPI_COMM_WORLD );
	t_gath += MPI_Wtime() - t0;

	/* 7. Times of each part (max over processes; average also for the communication) */
	double t_total = MPI_Wtime() - t_begin;
	double mine[4] = { t_total - t_exch - t_coll - t_gath, t_exch, t_coll, t_gath };
	double mx[4], sum[4];
	MPI_Reduce( mine, mx,  4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD );
	MPI_Reduce( mine, sum, 4, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD );
	if ( rank == 0 )
		fprintf( stderr, "comp %.3f exchange %.3f (avg %.3f) allreduce %.3f (avg %.3f) gather %.3f\n",
		         mx[0], mx[1], sum[1] / nprocs, mx[2], sum[2] / nprocs, mx[3] );

	/* 8. Free the local arrays and finish MPI. Only process 0 continues to the output code */
	free( surface );
	free( surfaceCopy );
	MPI_Finalize();
	if ( rank != 0 ) exit( 0 );

	/* Process 0: the output code below uses these names */
	surface = fullSurface;
	surfaceCopy = NULL;      /* free(NULL) is valid */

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
