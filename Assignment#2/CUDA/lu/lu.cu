
#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <polybench.h>
#include "lu.h"

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

#ifndef BX
#define BX 16
#endif

#ifndef BY
#define BY 16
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
    for (int p = 0; p < tile_n; ++p) {
        DATA_TYPE pivot = A[(k + p) * n + (k + p)];

        // Normalize the pivot row.
        for (int j = p + 1; j < tile_n; ++j)
            A[(k + p) * n + (k + j)] /= pivot;

        // Update the remaining part of the diagonal tile.
        for (int i = p + 1; i < tile_n; ++i) {
            DATA_TYPE lik = A[(k + i) * n + (k + p)];

            for (int j = p + 1; j < tile_n; ++j)
                A[(k + i) * n + (k + j)] -= lik * A[(k + p) * n + (k + j)];
        }
    }
}

/* Kernel 2: Calculate tiles to the right of the diagonal tile */
__global__ void lu_row_panel_tiles(DATA_TYPE *A, int n, int k, int tile_n)
{
    int tile_id = blockIdx.x; // Each block processes one tile to the right of the diagonal tile.

    int col_start = k + tile_n + tile_id * TILE_SIZE; // Starting column index of the tile
    int col_end = col_start + TILE_SIZE > n ? n : col_start + TILE_SIZE; // Ending column index of the tile

    // Process each row of the tile
    for (int r = 0; r < tile_n; ++r) {
        DATA_TYPE pivot = A[(k + r) * n + (k + r)];

        // Process each column of the tile
        for (int j = col_start; j < col_end; ++j) {
            DATA_TYPE value = A[(k + r) * n + j];

            // Subtract the contributions from the previous rows in the tile (only for non pivot rows)
            for (int p = 0; p < r; ++p)
                value -= A[(k + r) * n + (k + p)] * A[(k + p) * n + j];

            // Divide by the pivot to get the final value for this position in the tile
            A[(k + r) * n + j] = value / pivot;
        }
    }
}


/* Kernel 3: Calculate tiles below the diagonal tile */
__global__ void lu_col_panel_tiles(DATA_TYPE *A, int n, int k, int tile_n)
{
    int tile_id = blockIdx.x; // Each block processes one tile below the diagonal tile.

    int row_start = k + tile_n + tile_id * TILE_SIZE; // Starting row index of the tile
    int row_end = row_start + TILE_SIZE > n ? n : row_start + TILE_SIZE; // Ending row index of the tile

    // Process each row of the tile
    for (int i = row_start; i < row_end; ++i) {

        // Process each column of the tile
        for (int c = 0; c < tile_n; ++c) {
            DATA_TYPE value = A[i * n + (k + c)];

            // Subtract the contributions from the previous columns in the tile (only for non pivot columns)
            for (int p = 0; p < c; ++p)
                value -= A[i * n + (k + p)] * A[(k + p) * n + (k + c)];

            // Memorize the final value for this position in the tile
            A[i * n + (k + c)] = value;
        }
    }
}


/* Kernel 4: Update the trailing matrix (one cell per thread)*/
__global__ void lu_trailing_tiles(DATA_TYPE *A, int n, int k, int tile_n, int rem)
{
    int local_row = blockIdx.y * blockDim.y + threadIdx.y; // Local row index within the tile
    int local_col = blockIdx.x * blockDim.x + threadIdx.x; // Local column index within the tile

    // Check if the thread is within the bounds of the remaining matrix
    if (local_row >= rem || local_col >= rem)
        return;

    int i = k + tile_n + local_row;
    int j = k + tile_n + local_col;

    DATA_TYPE sum = (DATA_TYPE)0;

    // Compute contributions from the previously computed tiles
    for (int p = 0; p < tile_n; ++p)
        sum += A[i * n + (k + p)] * A[(k + p) * n + j];

    // Memorize the final value for this position in the trailing matrix
    A[i * n + j] -= sum;
}

/* Host function */
static void kernel_lu(int n, DATA_TYPE *h_A, DATA_TYPE *d_A, size_t nbytes)
{
    CUDA_CHECK(cudaMemcpy(d_A, h_A, nbytes, cudaMemcpyHostToDevice));

    for (int k = 0; k < n; k += TILE_SIZE) {
        int tile_n = n - k;

        if (tile_n > TILE_SIZE)
            tile_n = TILE_SIZE;

        // One block and one thread for the diagonal tile.
        lu_diagonal_tile<<<1, 1>>>(d_A, n, k, tile_n);
        CUDA_CHECK(cudaGetLastError());

        // Calculate the number of remaining rows and columns after processing the diagonal tile.
        int rem = n - (k + tile_n);

        // If there are no remaining rows or columns, continue to the next iteration.
        if (rem <= 0)
            continue;

        // Calculate the number of tiles needed for the remaining rows and columns.
        int num_tiles = (rem + TILE_SIZE - 1) / TILE_SIZE;

        // Calculate the row-panel tiles.
        lu_row_panel_tiles<<<num_tiles, 1>>>(d_A, n, k, tile_n);
        CUDA_CHECK(cudaGetLastError());

        // Calculate the column-panel tiles.
        lu_col_panel_tiles<<<num_tiles, 1>>>(d_A, n, k, tile_n);
        CUDA_CHECK(cudaGetLastError());

        // Update the trailing matrix.
        dim3 block(BX, BY); // Launch BX x BY threads per block.
        dim3 grid((rem + BX - 1) / BX, (rem + BY - 1) / BY); // Launch enough blocks to cover the remaining matrix.
        lu_trailing_tiles<<<grid, block>>>(d_A, n, k, tile_n, rem);
        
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

    polybench_start_instruments;

    kernel_lu(n, h_A, d_A, nbytes);

    polybench_stop_instruments;

    polybench_print_instruments;

    polybench_prevent_dce(print_array(n, (DATA_TYPE (*)[N])h_A));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFreeHost(h_A));

    return 0;
}