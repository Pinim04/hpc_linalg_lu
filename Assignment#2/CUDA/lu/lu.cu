/*
 * Tiled LU (teammate's implementation, branch Assignment#2-Start).
 *
 * Same factorization as the PolyBench kernel, stored in place, no pivoting:
 *   L = lower triangle INCLUDING the diagonal
 *   U = strictly upper triangle, unit diagonal implied (row k is divided by the pivot)
 *
 * Per tile step k (tile width TILE_SIZE, default 16):
 *   1. lu_diagonal_tile    <<<1, TxT>>>            diagonal tile factorized in shared memory,
 *                                                  one thread per element, __syncthreads per pivot
 *   2. lu_row_panel_tiles  <<<tiles, TILE_SIZE>>>  tiles to the right, one thread per column
 *   3. lu_col_panel_tiles  <<<tiles, TILE_SIZE>>>  tiles below, one thread per row
 *   4. lu_trailing_tiles   <<<grid, TxT>>>         trailing update, one element per thread; the
 *                                                  L and U panel pieces of the block are staged
 *                                                  in shared memory (sL, sU)
 *
 * T = TILE_SIZE. The 2D blocks are always T x T: the shared arrays are T x T and
 * kernels 1 and 4 need one thread per tile element.
 *
 * Build options (EXT_CXXFLAGS): -DTILE_SIZE=t (1..32: the blocks have t*t threads),
 * -DLU_N=n (custom size), -DLU_VERIFY (correctness check with lu_verify.h),
 * -DLU_NO_WARMUP (time the first run, including one-time start-up costs).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <cuda_profiler_api.h>
#include <polybench.h>

/* Custom size for testing: -DLU_N=37 (same option as lu_lib.cu). */
#ifdef LU_N
#define N LU_N
#endif

#include "lu.h"

#ifdef LU_VERIFY
#include "lu_verify.h"
#endif

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

/* Build-time guard: a block has TILE_SIZE*TILE_SIZE threads. */
#if TILE_SIZE < 1 || TILE_SIZE > 32
#error "lu.cu: TILE_SIZE must be between 1 and 32 (TILE_SIZE*TILE_SIZE threads per block, max 1024)"
#endif

#define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)


static void init_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
    int i, j;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            A[i][j] = ((DATA_TYPE)(i + 1) * (j + 1)) / n;

#ifdef LU_VERIFY
    lu_verify_fill(n, &A[0][0]); /* diagonally dominant test matrix */
#endif
}


static void print_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n))
{
    int i, j;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            fprintf(stderr, DATA_PRINTF_MODIFIER, A[i][j]);
            if ((i * n + j) % 20 == 0)
                fprintf(stderr, "\n");
        }

    fprintf(stderr, "\n");
}


/* Kernel 1: Factorize the diagonal tile */
__global__ void lu_diagonal_tile(DATA_TYPE *A, int n, int k, int tile_n)
{
    __shared__ DATA_TYPE tile[TILE_SIZE][TILE_SIZE]; // Shared memory for the diagonal tile so all threads can access it quickly.

    // Define which element of the tile this thread will work on.
    int row = threadIdx.y;
    int col = threadIdx.x;

    // Load the diagonal tile into shared memory.
    if (row < tile_n && col < tile_n) {
        tile[row][col] = A[(k + row) * n + (k + col)];
    }

    __syncthreads(); // Ensure all threads have loaded their data into shared memory.

    // Perform LU factorization on the diagonal tile in shared memory.
    for (int i = 0; i < tile_n; i++) {

        // If element is on the right of the pivot, normalize it.
        if (row == i && col > i) {
            tile[row][col] /= tile[i][i];
        }

        __syncthreads(); // Ensure all threads have updated their data before proceeding.

        // If element is in the trailing matrix, update it.
        if (row > i && col > i) {
            tile[row][col] -= tile[row][i] * tile[i][col];
        }

        __syncthreads(); // Ensure all threads have updated their data before proceeding to the next iteration.
    }

    // Write the updated diagonal tile back to global memory.
    if (row < tile_n && col < tile_n) {
        A[(k + row) * n + (k + col)] = tile[row][col];
    }
}

/* Kernel 2: Calculate tiles to the right of the diagonal tile */
__global__ void lu_row_panel_tiles(DATA_TYPE *A, int n, int k, int tile_n)
{
    int tile_id = blockIdx.x; // Identifies which row-panel tile this block is processing.

    int col = threadIdx.x; // Each thread processes one column of the tile.

    int j = k + tile_n + tile_id * TILE_SIZE + col; // Global column index for this thread.

    if (j >= n) return; // Ensure we don't go out of bounds.

    // Each thread processes one whole column of the tile
    for (int r = 0; r < tile_n; r++) {
        DATA_TYPE pivot = A[(k + r) * n + (k + r)];
        DATA_TYPE sum = 0.0;

        // Compute contributions from the previously computed tiles
        for (int p = 0; p < r; p++)
            sum += A[(k + r) * n + (k + p)] * A[(k + p) * n + j];
        
        // Update the value in the matrix
        A[(k + r) * n + j] = (A[(k + r) * n + j] - sum) / pivot;
    }
}


/* Kernel 3: Calculate tiles below the diagonal tile */
__global__ void lu_col_panel_tiles(DATA_TYPE *A, int n, int k, int tile_n)
{
    int tile_id = blockIdx.x; // Identifies which column-panel tile this block is processing.

    int row = threadIdx.x; // Each thread processes one row of the tile.

    int i = k + tile_n + tile_id * TILE_SIZE + row; // Global row index for this thread.

    if (i >= n) return; // Ensure we don't go out of bounds.

    // Each thread processes one whole row of the tile
    for (int c = 0; c < tile_n; c++) {
        DATA_TYPE sum = 0.0;

        // Compute contributions from the previously computed tiles
        for (int p = 0; p < c; p++)
            sum += A[i * n + (k + p)] * A[(k + p) * n + (k + c)];

        // Update the value in the matrix
        A[i * n + (k + c)] -= sum;
    }
}


/* Kernel 4: Update the trailing matrix (one cell per thread)*/
__global__ void lu_trailing_tiles(DATA_TYPE *A, int n, int k, int tile_n, int rem)
{
    __shared__ DATA_TYPE sL[TILE_SIZE][TILE_SIZE]; // Shared memory for the L panel
    __shared__ DATA_TYPE sU[TILE_SIZE][TILE_SIZE]; // Shared memory for the U panel

    int local_row = blockIdx.y * blockDim.y + threadIdx.y; // Local row index within the trailing matrix
    int local_col = blockIdx.x * blockDim.x + threadIdx.x; // Local column index within the trailing matrix

    int i = k + tile_n + local_row; // Global row index in the trailing matrix
    int j = k + tile_n + local_col; // Global column index in the trailing matrix

    // If the thread coordinates are within the bounds of L-panel, load corresponding L-cell into shared memory.
    if(local_row < rem && threadIdx.x < tile_n) {
        sL[threadIdx.y][threadIdx.x] = A[i * n + (k + threadIdx.x)];
    }

    // If the thread coordinates are within the bounds of the U-panel, load corresponding U-cell into shared memory.
    if(local_col < rem && threadIdx.y < tile_n) {
        sU[threadIdx.y][threadIdx.x] = A[(k + threadIdx.y) * n + j];
    }

    __syncthreads(); // Ensure all threads have loaded their data into shared memory.

    // Each thread computes the contribution to its assigned cell in the trailing matrix.
    if (local_row < rem && local_col < rem) {
        DATA_TYPE sum = 0.0;

        // Compute contributions from the previously computed tiles
        for (int p = 0; p < tile_n; p++)
            sum += sL[threadIdx.y][p] * sU[p][threadIdx.x];

        // Memorize the final value for this position in the trailing matrix
        A[i * n + j] -= sum;
    }
}

/* Host function */
static void kernel_lu(int n, DATA_TYPE *h_A, DATA_TYPE *d_A, size_t nbytes)
{
    CUDA_CHECK(cudaMemcpy(d_A, h_A, nbytes, cudaMemcpyHostToDevice));

    for (int k = 0; k < n; k += TILE_SIZE) {
        int tile_n = n - k > TILE_SIZE ? TILE_SIZE : n - k; // Determine the size of the current tile (it may be smaller than TILE_SIZE at the edges).

        dim3 blockDiagonal(TILE_SIZE, TILE_SIZE); // Launch TILE_SIZE x TILE_SIZE threads in one block for the diagonal tile.
        lu_diagonal_tile<<<1, blockDiagonal>>>(d_A, n, k, tile_n);
        CUDA_CHECK(cudaGetLastError());

        // Calculate the number of remaining rows and columns after processing the diagonal tile.
        int rem = n - (k + tile_n);

        // If there are no remaining rows or columns, continue to the next iteration.
        if (rem <= 0)
            continue;

        // Calculate the number of tiles needed for the remaining rows and columns.
        int num_tiles = (rem + TILE_SIZE - 1) / TILE_SIZE;

        // Calculate the row-panel tiles.
        lu_row_panel_tiles<<<num_tiles, TILE_SIZE>>>(d_A, n, k, tile_n);
        CUDA_CHECK(cudaGetLastError());

        // Calculate the column-panel tiles.
        lu_col_panel_tiles<<<num_tiles, TILE_SIZE>>>(d_A, n, k, tile_n);
        CUDA_CHECK(cudaGetLastError());

        // Update the trailing matrix.
        dim3 blockTrailing(TILE_SIZE, TILE_SIZE); // Launch TILE_SIZE x TILE_SIZE threads per block.
        dim3 grid(num_tiles, num_tiles); // One block per tile of the remaining matrix.
        lu_trailing_tiles<<<grid, blockTrailing>>>(d_A, n, k, tile_n, rem);
        
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_A, d_A, nbytes, cudaMemcpyDeviceToHost));
}

/* Main */

int main(int argc, char **argv)
{
    int n = N;
    size_t nbytes = sizeof(DATA_TYPE) * (size_t)n * (size_t)n;

    DATA_TYPE *h_A = NULL;
    DATA_TYPE *d_A = NULL;

    CUDA_CHECK(cudaMallocHost((void **)&h_A, nbytes));
    CUDA_CHECK(cudaMalloc((void **)&d_A, nbytes));

    init_array(n, (DATA_TYPE (*)[N])h_A);

#ifdef LU_VERIFY
    DATA_TYPE *A0 = (DATA_TYPE *)malloc(nbytes); /* original matrix */
    memcpy(A0, h_A, nbytes);
#endif

#ifndef LU_NO_WARMUP
    /* Untimed warm-up on a copy of the input, so one-time start-up costs
       (module loading, first launches) are not measured. Same policy in all versions. */
    {
        DATA_TYPE *h_tmp = NULL;
        CUDA_CHECK(cudaMallocHost((void **)&h_tmp, nbytes));
        memcpy(h_tmp, h_A, nbytes);
        kernel_lu(n, h_tmp, d_A, nbytes);
        CUDA_CHECK(cudaFreeHost(h_tmp));
    }
#endif

    /* nvprof --profile-from-start off records only the region between cudaProfilerStart and
       cudaProfilerStop, i.e. the timed factorization and not the warm-up (NVIDIA Profiler
       User's Guide, "Focused Profiling"). Both calls are outside the timer. */
    CUDA_CHECK(cudaProfilerStart());

    polybench_start_instruments;

    kernel_lu(n, h_A, d_A, nbytes);

    polybench_stop_instruments;

    CUDA_CHECK(cudaProfilerStop());

    polybench_print_instruments;

#ifdef LU_VERIFY
    char label[32];
    snprintf(label, sizeof(label), "TILE_SIZE=%d", TILE_SIZE);
    lu_verify_report(n, label, A0, h_A);
    free(A0);
#endif

    polybench_prevent_dce(print_array(n, (DATA_TYPE (*)[N])h_A));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFreeHost(h_A));

    return 0;
}