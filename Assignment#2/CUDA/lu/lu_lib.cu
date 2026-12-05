#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include <unistd.h>

/* Include polybench common header. */

#include <polybench.h>

/* Custom size for testing: -DLU_N=37. Don't use -DN=37 here: cusolverDn.h has
   parameters named N, and a command-line macro would rewrite them. Defining N
   after the library headers is safe. */
#ifdef LU_N
#define N LU_N
#endif

/* Include benchmark-specific header. */
/* Default data type is float, default size is 1024. */
#include "lu.h"

/*
 * Blocked LU as a host loop over library calls (cuSOLVER getrf + cuBLAS
 * trsm/gemm).
 *
 * Same factorization as lu.cu (and as the PolyBench kernel), stored in place,
 * no pivoting: L = lower triangle INCLUDING the diagonal U = strictly upper
 * triangle, unit diagonal implied
 *
 * Sources for the structure (see Assignment#2/NOTES_blocked_lu.md, "Session
 * 2026-12-05"):
 *   - Reference LAPACK SGETRF, "right-looking Level 3 BLAS version":
 *     https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/SRC/sgetrf.f
 *   - MAGMA magma_sgetrf_nopiv_gpu (the same loop without pivoting):
 *     https://github.com/icl-utk-edu/magma/blob/v2.10.0/src/zgetrf_nopiv_gpu.cpp
 *   - cuSOLVER doc 2.4.2.4: "If devIpiv is null, no pivoting is performed."
 *   - cuBLAS doc 1.1: "the cuBLAS library uses column-major storage".
 *     So the libraries see the row-major buffer as A^T.
 *
 * -DLU_VERIFY replaces the PolyBench init (which is rank 1, so the
 * factorization divides by ~0 and fills the matrix with NaN) with a diagonally
 * dominant matrix, and checks the GPU result against a plain CPU LU of the same
 * variant.
 */

/* The S (single precision) library routines are used below: DATA_TYPE must be
 * float. */
static_assert(std::is_same<DATA_TYPE, float>::value,
              "lu_lib.cu uses cusolverDnS*/cublasS*: DATA_TYPE must be float");

/* ------------------------------------------------------------------------- */

/* Array initialization. */
static void init_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n)) {

  int i, j;

  for (i = 0; i < n; i++)

    for (j = 0; j < n; j++)

#ifdef LU_VERIFY
      /* diagonally dominant: no pivoting needed, factorization is well defined
       */
      A[i][j] = (i == j)
                    ? (DATA_TYPE)n
                    : (DATA_TYPE)((i * 7 + j * 13) % 17) / 17 - (DATA_TYPE)0.5;
#else
      A[i][j] = ((DATA_TYPE)(i + 1) * (j + 1)) / n;
#endif
}

/* DCE code. Must scan the entire live-out data.
  Can be used also to check the correctness of the output. */
static void print_array(int n, DATA_TYPE POLYBENCH_2D(A, N, N, n, n)) {

  int i, j;

  for (i = 0; i < n; i++)

    for (j = 0; j < n; j++) {

      fprintf(stderr, DATA_PRINTF_MODIFIER, A[i][j]);

      if ((i * n + j) % 20 == 0)

        fprintf(stderr, "\n");
    }

  fprintf(stderr, "\n");
}

/* ------------------------------------------------------------------------- */
/* Error checking                                                             */
/* ------------------------------------------------------------------------- */

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/* cuBLAS and cuSOLVER return their own status enums. The numeric code is
   printed because CUDA 10.2 (Jetson Nano) has no status-to-string function for
   these libraries. Look up the code in cublas_api.h / cusolver_common.h. */
#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t st = (call);                                                \
    if (st != CUBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "cuBLAS error at %s:%d: status %d\n", __FILE__,          \
              __LINE__, (int)st);                                              \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define CUSOLVER_CHECK(call)                                                   \
  do {                                                                         \
    cusolverStatus_t st = (call);                                              \
    if (st != CUSOLVER_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuSOLVER error at %s:%d: status %d\n", __FILE__,        \
              __LINE__, (int)st);                                              \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/* ------------------------------------------------------------------------- */

/* Main computational kernel. The whole function will be timed, including the
 * call and return. */
static void kernel_lu(int n, DATA_TYPE *h_A, DATA_TYPE *d_A, size_t nbytes,
                      cusolverDnHandle_t solver, DATA_TYPE *d_work,
                      int *d_info) {

  CUDA_CHECK(cudaMemcpy(d_A, h_A, nbytes, cudaMemcpyHostToDevice));

  CUSOLVER_CHECK(cusolverDnSgetrf(solver, n, n, d_A, n, d_work, NULL, d_info));

  CUDA_CHECK(cudaMemcpy(h_A, d_A, nbytes, cudaMemcpyDeviceToHost));
}

#ifdef LU_VERIFY
/* Plain CPU LU, same variant as the GPU code (row k divided by the pivot). */
static void lu_reference(int n, DATA_TYPE *A) {
  for (int k = 0; k < n - 1; k++) {
    for (int j = k + 1; j < n; j++)
      A[k * n + j] /= A[k * n + k];
    for (int i = k + 1; i < n; i++)
      for (int j = k + 1; j < n; j++)
        A[i * n + j] -= A[i * n + k] * A[k * n + j];
  }
}
#endif

int main(int argc, char **argv) {
  /* Retrieve problem size. */
  int n = N;
  size_t nbytes = sizeof(DATA_TYPE) * (size_t)n * (size_t)n;

  /* Variable declaration/allocation. */
  DATA_TYPE *h_A = NULL;
  DATA_TYPE *d_A = NULL;

  /* Solver functions */
  cusolverDnHandle_t solver;
  cublasHandle_t blas;
  CUSOLVER_CHECK(cusolverDnCreate(&solver));
  CUBLAS_CHECK(cublasCreate(&blas));

  /* Cuda utils */
  int *d_info;
  CUDA_CHECK(cudaMalloc((void **)&d_info, sizeof(int)));
  float *d_work = nullptr; /* device workspace for getrf */
  int lwork = 0;

  /* mem allocation */
  CUDA_CHECK(cudaMallocHost((void **)&h_A, nbytes));
  CUDA_CHECK(cudaMalloc((void **)&d_A, nbytes));

  /* Initialize array(s). */
  init_array(n, (DATA_TYPE(*)[N])h_A);

#ifdef LU_VERIFY
  DATA_TYPE *ref = (DATA_TYPE *)malloc(nbytes);
  memcpy(ref, h_A, nbytes);
#endif

  CUSOLVER_CHECK(cusolverDnSgetrf_bufferSize(solver, n, n, d_A, n, &lwork));
  CUDA_CHECK(cudaMalloc((void **)&d_work, sizeof(float) * lwork));

  /* Start timer. */
  polybench_start_instruments;

  /* Run kernel. */
  kernel_lu(n, h_A, d_A, nbytes, solver, d_work, d_info);

  /* Stop and print timer. */
  polybench_stop_instruments;
  polybench_print_instruments;

  /* check cusolver out flag */
  int info;
  CUDA_CHECK(cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
  if (info != 0)
    printf("cuSOLVER info: %d\n", info);

#ifdef LU_VERIFY
  lu_reference(n, ref);
  /* element-wise relative error; the 1e-3 floor keeps entries close to 0 from
   * dominating */
  double max_abs = 0.0, max_rel = 0.0;
  int bad = 0;
  for (size_t idx = 0; idx < (size_t)n * n; idx++) {
    if (!isfinite(h_A[idx]))
      bad++;
    double d = fabs((double)h_A[idx] - (double)ref[idx]);
    double r = d / fmax(fabs((double)ref[idx]), 1e-3);
    if (d > max_abs)
      max_abs = d;
    if (r > max_rel)
      max_rel = r;
  }
  printf("VERIFY n=%d: max|gpu-cpu| = %.3e, max relative = %.3e, non-finite = "
         "%d -> %s\n",
         n, max_abs, max_rel, bad,
         (bad == 0 && max_rel < 1e-3) ? "PASS" : "FAIL");
  free(ref);
#endif

  /* Prevent dead-code elimination. All live-out data must be printed by the
   * function call in argument. */
  polybench_prevent_dce(print_array(n, (DATA_TYPE(*)[N])h_A));

  /* Be clean. */
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFreeHost(h_A));
  CUDA_CHECK(cudaFree(d_info));
  CUDA_CHECK(cudaFree(d_work));
  CUSOLVER_CHECK(cusolverDnDestroy(solver));
  CUBLAS_CHECK(cublasDestroy(blas));

  return 0;
}
