#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <cuda_runtime.h>

/* Include polybench common header. */

#include <polybench.h>

/* Include benchmark-specific header. */
/* Default data type is double, default size is 1024. */
#include "lu.h"

/*
 * Two implementations live in this file:
 *
 *   default         blocked (tiled) right-looking LU, panel width LU_B
 *   -DLU_UNBLOCKED  original version: one div_row + one rank-1 trailing update per pivot
 *
 * Both compute the same factorization, stored in place:
 *   L = lower triangle INCLUDING the diagonal
 *   U = strictly upper triangle, unit diagonal implied (row k is divided by the pivot)
 *
 * -DLU_VERIFY replaces the PolyBench init (which is rank 1, so the factorization
 * divides by ~0 and fills the matrix with NaN) with a diagonally dominant matrix,
 * and checks the GPU result against a plain CPU LU of the same variant.
 */

/* ------------------------------------------------------------------------- */
/* Tunables                                                                   */
/* ------------------------------------------------------------------------- */

/* Unblocked version: 2D block shape for the trailing update. */
#ifndef BX
#define BX 64
#endif

#ifndef BY
#define BY 1
#endif

/* Blocked version: panel width B. Also the inner dimension of the trailing GEMM.
   lu_diag uses one thread per element of the B x B block, so B*B <= 1024. */
#ifndef LU_B
#define LU_B 32
#endif

#if LU_B < 1 || LU_B > 32
#error "LU_B must be between 1 and 32"
#endif

#define PANEL_THREADS 128   /* row panel: threads (= columns) per block      */
#define COL_ROWS      128   /* column panel: rows (= threads) per block       */
#define TILE          64    /* trailing GEMM: each block updates TILE x TILE  */
#define TT            16    /* trailing GEMM: TT x TT threads per block       */
#define MR            (TILE / TT)  /* each thread updates MR x MR elements    */

/* ------------------------------------------------------------------------- */

/* Array initialization. */
static void init_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n)){

    int i, j;

    for (i = 0; i < n; i++)

        for (j = 0; j < n; j++)

#ifdef LU_VERIFY
        /* diagonally dominant: no pivoting needed, factorization is well defined */
        A[i][j] = (i == j) ? (DATA_TYPE)n : (DATA_TYPE)((i * 7 + j * 13) % 17) / 17 - (DATA_TYPE)0.5;
#else
        A[i][j] = ((DATA_TYPE)(i + 1) * (j + 1)) / n;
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

#ifdef LU_UNBLOCKED

/* ========================================================================= */
/* Unblocked version (one pivot per iteration)                                */
/* ========================================================================= */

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

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_A, d_A, nbytes, cudaMemcpyDeviceToHost));

}

#else

/* ========================================================================= */
/* Blocked version                                                            */
/*                                                                            */
/* For each block step kb = 0, B, 2B, ... the matrix is split as              */
/*                                                                            */
/*            kb      ke=kb+B        n                                        */
/*        kb  +--------+-------------+       L*U in blocks must equal A:      */
/*            |  A11   |    A12      |         A11 = L11*U11        (step 1)  */
/*        ke  +--------+-------------+         A12 = L11*U12        (step 2)  */
/*            |  A21   |    A22      |         A21 = L21*U11        (step 3)  */
/*            |        |             |         A22 = L21*U12 + L22*U22        */
/*        n   +--------+-------------+           -> A22 -= L21*U12  (step 4)  */
/*                                                                            */
/* After step 4, A22 holds L22*U22 and the next block step factors it.        */
/* ========================================================================= */

/* Step 1: factor the diagonal block A11 = L11 * U11 in shared memory.
   Launch: 1 block of LU_B x LU_B threads, thread (ty, tx) owns element (ty, tx).
   bs = actual block size (smaller than LU_B only for the last block). */
__global__ void lu_diag(DATA_TYPE * __restrict__ A, int kb, int bs, int n) {

    __shared__ DATA_TYPE s[LU_B][LU_B + 1];     /* +1 column: avoid bank conflicts */

    int tx = threadIdx.x, ty = threadIdx.y;
    bool inside = (tx < bs && ty < bs);

    if (inside) s[ty][tx] = A[(kb + ty) * n + (kb + tx)];
    __syncthreads();

    /* exactly the unblocked algorithm, restricted to the bs x bs block */
    for (int k = 0; k < bs; k++) {

        if (inside && ty == k && tx > k) s[k][tx] = s[k][tx] / s[k][k];            /* div_row  */
        __syncthreads();

        if (inside && ty > k && tx > k) s[ty][tx] = s[ty][tx] - s[ty][k] * s[k][tx]; /* trailing */
        __syncthreads();
    }

    if (inside) A[(kb + ty) * n + (kb + tx)] = s[ty][tx];
}

/* Step 2: row panel. Solve L11 * U12 = A12 for U12 (forward substitution).
   One thread per column j of the panel; each thread walks down the LU_B rows:
       U12[r][j] = ( A12[r][j] - sum_{m<r} L11[r][m] * U12[m][j] ) / L11[r][r]
   Consecutive threads read consecutive columns of the same row -> coalesced. */
__global__ void lu_row_panel(DATA_TYPE * __restrict__ A, int kb, int n) {

    __shared__ DATA_TYPE L11[LU_B][LU_B];

    for (int idx = threadIdx.x; idx < LU_B * LU_B; idx += blockDim.x) {
        int r = idx / LU_B, c = idx % LU_B;
        L11[r][c] = A[(kb + r) * n + (kb + c)];
    }
    __syncthreads();

    int j = kb + LU_B + blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;

    DATA_TYPE u[LU_B];      /* this column's results, kept in registers */

    #pragma unroll
    for (int r = 0; r < LU_B; r++) {

        DATA_TYPE s = A[(kb + r) * n + j];

        #pragma unroll
        for (int m = 0; m < r; m++) s = s - L11[r][m] * u[m];   /* L11[r][m]: same for all threads -> broadcast */

        u[r] = s / L11[r][r];
        A[(kb + r) * n + j] = u[r];
    }
}

/* Step 3: column panel. Solve L21 * U11 = A21 for L21.
   U11 has a unit diagonal, so no division:
       L21[i][c] = A21[i][c] - sum_{m<c} L21[i][m] * U11[m][c]
   One thread per row. A row segment is only LU_B floats, so reading it directly
   per thread would be uncoalesced (threads n floats apart). Instead the block loads
   its COL_ROWS x LU_B tile into shared memory with coalesced reads, solves there,
   and writes it back coalesced. */
__global__ void lu_col_panel(DATA_TYPE * __restrict__ A, int kb, int n) {

    __shared__ DATA_TYPE U11[LU_B][LU_B];
    __shared__ DATA_TYPE T[COL_ROWS][LU_B + 1];   /* +1: thread r reads T[r][m], stride LU_B+1 -> no bank conflicts */

    int row0 = kb + LU_B + blockIdx.x * COL_ROWS;

    for (int idx = threadIdx.x; idx < LU_B * LU_B; idx += blockDim.x) {
        int r = idx / LU_B, c = idx % LU_B;
        U11[r][c] = A[(kb + r) * n + (kb + c)];
    }
    for (int idx = threadIdx.x; idx < COL_ROWS * LU_B; idx += blockDim.x) {
        int r = idx / LU_B, c = idx % LU_B;       /* consecutive threads -> consecutive columns */
        if (row0 + r < n) T[r][c] = A[(row0 + r) * n + (kb + c)];
    }
    __syncthreads();

    int r = threadIdx.x;
    if (row0 + r < n) {
        /* column 0 never changes (empty sum) */
        #pragma unroll
        for (int c = 1; c < LU_B; c++) {
            DATA_TYPE s = T[r][c];
            #pragma unroll
            for (int m = 0; m < c; m++) s = s - T[r][m] * U11[m][c];
            T[r][c] = s;
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < COL_ROWS * LU_B; idx += blockDim.x) {
        int rr = idx / LU_B, c = idx % LU_B;
        if (row0 + rr < n) A[(row0 + rr) * n + (kb + c)] = T[rr][c];
    }
}

/* Step 4: trailing update A22 -= L21 * U12 (a GEMM with inner dimension LU_B).
   Block (bx, by) updates the TILE x TILE output tile starting at (i0, j0).
   - L21 tile (TILE rows x LU_B) and U12 tile (LU_B x TILE cols) go to shared memory once.
   - Thread (tx, ty) owns MR x MR outputs at rows i0 + ty + TT*ii, cols j0 + tx + TT*jj.
     The stride-TT layout keeps global loads/stores coalesced (consecutive tx ->
     consecutive columns) and shared reads conflict-free.
   - Each output is read once, gets all LU_B subtractions in a register, written once.
     That is the whole point of blocking: LU_B updates per DRAM round trip instead of 1. */
__global__ void lu_trailing_gemm(DATA_TYPE * __restrict__ A, int kb, int n) {

    __shared__ DATA_TYPE Ls[LU_B][TILE + 1];   /* L21 tile, transposed: Ls[k][row] */
    __shared__ DATA_TYPE Us[LU_B][TILE];       /* U12 tile:             Us[k][col] */

    int ke = kb + LU_B;
    int i0 = ke + blockIdx.y * TILE;
    int j0 = ke + blockIdx.x * TILE;
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * TT + tx;

    for (int idx = tid; idx < TILE * LU_B; idx += TT * TT) {
        /* L21: consecutive threads read consecutive k along one row */
        int r = idx / LU_B, k = idx % LU_B;
        int gi = i0 + r;
        Ls[k][r] = (gi < n) ? A[gi * n + (kb + k)] : (DATA_TYPE)0;

        /* U12: consecutive threads read consecutive columns along one row */
        int kk = idx / TILE, c = idx % TILE;
        int gj = j0 + c;
        Us[kk][c] = (gj < n) ? A[(kb + kk) * n + gj] : (DATA_TYPE)0;
    }
    __syncthreads();

    DATA_TYPE acc[MR][MR];

    #pragma unroll
    for (int ii = 0; ii < MR; ii++) {
        #pragma unroll
        for (int jj = 0; jj < MR; jj++) {
            int gi = i0 + ty + TT * ii, gj = j0 + tx + TT * jj;
            acc[ii][jj] = (gi < n && gj < n) ? A[gi * n + gj] : (DATA_TYPE)0;
        }
    }

    #pragma unroll
    for (int k = 0; k < LU_B; k++) {        /* same k order as the unblocked algorithm */

        DATA_TYPE a[MR], b[MR];

        #pragma unroll
        for (int ii = 0; ii < MR; ii++) a[ii] = Ls[k][ty + TT * ii];
        #pragma unroll
        for (int jj = 0; jj < MR; jj++) b[jj] = Us[k][tx + TT * jj];

        #pragma unroll
        for (int ii = 0; ii < MR; ii++)
            #pragma unroll
            for (int jj = 0; jj < MR; jj++)
                acc[ii][jj] = acc[ii][jj] - a[ii] * b[jj];
    }

    #pragma unroll
    for (int ii = 0; ii < MR; ii++) {
        #pragma unroll
        for (int jj = 0; jj < MR; jj++) {
            int gi = i0 + ty + TT * ii, gj = j0 + tx + TT * jj;
            if (gi < n && gj < n) A[gi * n + gj] = acc[ii][jj];
        }
    }
}

/* Main computational kernel. The whole function will be timed, including the call and return. */
static void kernel_lu(int n, DATA_TYPE *h_A, DATA_TYPE *d_A, size_t nbytes){

    CUDA_CHECK(cudaMemcpy(d_A, h_A, nbytes, cudaMemcpyHostToDevice));

    for (int kb = 0; kb < n; kb += LU_B) {

        int bs  = (n - kb < LU_B) ? (n - kb) : LU_B;   /* last block may be smaller */
        int rem = n - kb - bs;                          /* size of A22 */

        /* step 1: A11 = L11 * U11 */
        lu_diag<<<1, dim3(LU_B, LU_B)>>>(d_A, kb, bs, n);

        if (rem <= 0) break;                            /* last block: nothing to the right or below */

        /* steps 2 and 3 only depend on step 1, not on each other */
        lu_row_panel<<<(rem + PANEL_THREADS - 1) / PANEL_THREADS, PANEL_THREADS>>>(d_A, kb, n);
        lu_col_panel<<<(rem + COL_ROWS - 1) / COL_ROWS, COL_ROWS>>>(d_A, kb, n);

        /* step 4: A22 -= L21 * U12 */
        dim3 grid((rem + TILE - 1) / TILE, (rem + TILE - 1) / TILE);
        lu_trailing_gemm<<<grid, dim3(TT, TT)>>>(d_A, kb, n);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_A, d_A, nbytes, cudaMemcpyDeviceToHost));

}

#endif /* LU_UNBLOCKED */

#ifdef LU_VERIFY
/* Plain CPU LU, same variant as the GPU code (row k divided by the pivot). */
static void lu_reference(int n, DATA_TYPE *A) {
    for (int k = 0; k < n - 1; k++) {
        for (int j = k + 1; j < n; j++) A[k * n + j] /= A[k * n + k];
        for (int i = k + 1; i < n; i++)
            for (int j = k + 1; j < n; j++)
                A[i * n + j] -= A[i * n + k] * A[k * n + j];
    }
}
#endif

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
    DATA_TYPE *ref = (DATA_TYPE *)malloc(nbytes);
    memcpy(ref, h_A, nbytes);
#endif

    /* Start timer. */
    polybench_start_instruments;

    /* Run kernel. */
    kernel_lu(n, h_A, d_A, nbytes);

    /* Stop and print timer. */
    polybench_stop_instruments;
    polybench_print_instruments;

#ifdef LU_VERIFY
    lu_reference(n, ref);
    /* element-wise relative error; the 1e-3 floor keeps entries close to 0 from dominating */
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (size_t idx = 0; idx < (size_t)n * n; idx++) {
        if (!isfinite(h_A[idx])) bad++;
        double d = fabs((double)h_A[idx] - (double)ref[idx]);
        double r = d / fmax(fabs((double)ref[idx]), 1e-3);
        if (d > max_abs) max_abs = d;
        if (r > max_rel) max_rel = r;
    }
    printf("VERIFY n=%d B=%d: max|gpu-cpu| = %.3e, max relative = %.3e, non-finite = %d -> %s\n",
           n, LU_B, max_abs, max_rel, bad, (bad == 0 && max_rel < 1e-3) ? "PASS" : "FAIL");
    free(ref);
#endif

    /* Prevent dead-code elimination. All live-out data must be printed by the function call in argument. */
    polybench_prevent_dce(print_array(n, (DATA_TYPE(*)[N])h_A));

    /* Be clean. */
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFreeHost(h_A));

    return 0;
}
