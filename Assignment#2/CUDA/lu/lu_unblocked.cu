/*
 * Unblocked LU
 *
 * Same factorization as the PolyBench kernel, stored in place, no pivoting:
 *   L = lower triangle INCLUDING the diagonal
 *   U = strictly upper triangle, unit diagonal implied (row k is divided by the pivot)
 *
 * For k = 0 .. n-2: lu_div_row (row k /= pivot, Level-1-like) + lu_trailing
 * (rank-1 update of the trailing matrix, Level-2-like): 2(n-1) launches.
 *
 * Build options (EXT_CXXFLAGS): -DBX=x -DBY=y (lu_trailing block, best 64x1 on the
 * Nano), -DLU_N=n (custom size), -DLU_VERIFY (correctness check with lu_verify.h),
 * -DLU_NO_WARMUP (time the first run, including one-time start-up costs).
 */

#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

/* Include polybench common header. */

#include <polybench.h>

/* Custom size for testing: -DLU_N=37 (same option as lu_lib.cu). */
#ifdef LU_N
#define N LU_N
#endif

/* Include benchmark-specific header. */
/* Default data type is float, default size is 1024. */
#include "lu.h"

#ifdef LU_VERIFY
#include "lu_verify.h"
#endif

#ifndef BX
#define BX 64
#endif

#ifndef BY
#define BY 1
#endif

/* Array initialization. */
static void init_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n)){

    int i, j;

    for (i = 0; i < n; i++)

        for (j = 0; j < n; j++)

        A[i][j] = ((DATA_TYPE)(i + 1) * (j + 1)) / n;

#ifdef LU_VERIFY
    lu_verify_fill(n, &A[0][0]); /* diagonally dominant test matrix */
#endif
}

/* DCE code. Must scan the entire live-out data.
  Can be used also to check the correctness of the output. */
static void print_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n)){

    int i, j;

    for (i = 0; i < n; i++)

        for (j = 0; j < n; j++){

        fprintf(stderr, DATA_PRINTF_MODIFIER, A[i][j]);

        if ((i * n + j) % 20 == 0)

            fprintf(stderr, "\n");

        }

    fprintf(stderr, "\n");

}

#define CUDA_CHECK(call)                                                                                 \
    do {                                                                                                 \
        cudaError_t err = (call);                                                                        \
        if (err != cudaSuccess) {                                                                        \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err));   \
            exit(EXIT_FAILURE);                                                                          \
        }                                                                                                \
    } while (0)

__global__ void lu_div_row(DATA_TYPE * __restrict__ A, const DATA_TYPE * __restrict__ pivot_ptr, int k, int n) {

    int j = blockIdx.x * blockDim.x + threadIdx.x + (k + 1);
    
    if (j < n) {
        
        A[k * n + j] = A[k * n + j] / (*pivot_ptr);
        
    }
    
}

__global__ void lu_trailing(DATA_TYPE * __restrict__ A, const DATA_TYPE * __restrict__ col_k, const DATA_TYPE * __restrict__ row_k, int k, int n) {

    int i = blockIdx.y * blockDim.y + threadIdx.y + (k + 1);
    
    int j = blockIdx.x * blockDim.x + threadIdx.x + (k + 1);

    if (i < n && j < n) {
        
        A[i * n + j] = A[i * n + j] - col_k[i * n] * row_k[j];
        
    }
    
}

/* Main computational kernel. The whole function will be timed, including the call and return. */
static void kernel_lu(int n, DATA_TYPE *h_A, DATA_TYPE *d_A, size_t nbytes){

    CUDA_CHECK(cudaMemcpy(d_A, h_A, nbytes, cudaMemcpyHostToDevice));

    int block1D = 256;
    dim3 block2D(BX, BY); // put all 32 threads of a warp in the x dimension to promote coalescing

    for(int k = 0; k < n - 1; k++){

        int rem = n - (k + 1);

        int grid1D = (rem + block1D - 1) / block1D;
        lu_div_row<<<grid1D, block1D>>>(d_A, &d_A[k * n + k], k, n);

        dim3 grid2D((rem + block2D.x - 1) / block2D.x, (rem + block2D.y - 1) / block2D.y);
        lu_trailing<<<grid2D, block2D>>>(d_A, &d_A[k], &d_A[k * n], k, n);

    }

    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_A, d_A, nbytes, cudaMemcpyDeviceToHost));

}

int main(int argc, char **argv)
{
    /* Retrieve problem size. */
    int n = N;
    size_t nbytes = sizeof(DATA_TYPE) * (size_t)n * (size_t)n;

    /* Variable declaration/allocation. */
    DATA_TYPE *h_A = NULL;
    DATA_TYPE *d_A = NULL;

    CUDA_CHECK(cudaMallocHost((void**)&h_A, nbytes));
    CUDA_CHECK(cudaMalloc((void**)&d_A, nbytes));

    /* Initialize array(s). */
    init_array(n, (DATA_TYPE(*)[N])h_A);

#ifdef LU_VERIFY
    DATA_TYPE *A0 = (DATA_TYPE *)malloc(nbytes); /* original matrix */
    memcpy(A0, h_A, nbytes);
#endif

#ifndef LU_NO_WARMUP
    /* Untimed warm-up on a copy of the input, so one-time start-up costs
       (module loading, first launches) are not measured. Same policy in all versions. */
    {
        DATA_TYPE *h_tmp = NULL;
        CUDA_CHECK(cudaMallocHost((void**)&h_tmp, nbytes));
        memcpy(h_tmp, h_A, nbytes);
        kernel_lu(n, h_tmp, d_A, nbytes);
        CUDA_CHECK(cudaFreeHost(h_tmp));
    }
#endif

    /* nvprof --profile-from-start off records only the region between cudaProfilerStart and
       cudaProfilerStop, i.e. the timed factorization and not the warm-up (NVIDIA Profiler
       User's Guide, "Focused Profiling"). Both calls are outside the timer. */
    CUDA_CHECK(cudaProfilerStart());

    /* Start timer. */
    polybench_start_instruments;

    /* Run kernel. */
    kernel_lu(n, h_A, d_A, nbytes);

    /* Stop and print timer. */
    polybench_stop_instruments;
    CUDA_CHECK(cudaProfilerStop());
    polybench_print_instruments;

#ifdef LU_VERIFY
    char label[32];
    snprintf(label, sizeof(label), "BX=%d BY=%d", BX, BY);
    lu_verify_report(n, label, A0, h_A);
    free(A0);
#endif

    /* Prevent dead-code elimination. All live-out data must be printed by the function call in argument. */
    polybench_prevent_dce(print_array(n, (DATA_TYPE(*)[N])h_A));

    /* Be clean. */
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFreeHost(h_A));

    return 0;
}