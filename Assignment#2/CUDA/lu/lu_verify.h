#ifndef LU_VERIFY_H
#define LU_VERIFY_H

/*
 * Shared correctness check for every LU implementation in this folder (-DLU_VERIFY).
 * Include it after "lu.h" (it needs DATA_TYPE). Header-only: all functions are static,
 * so it is compiled together with each .cu file and needs no extra Makefile rule.
 *
 * Factorization convention (same as the PolyBench kernel), row-major, in place:
 *   L = lower triangle INCLUDING the diagonal
 *   U = strictly upper triangle, unit diagonal implied (row k is divided by the pivot)
 *
 * The PolyBench init is rank 1, so the factorization breaks down (zero pivot at k = 1)
 * and the output is mostly NaN. LU_VERIFY builds use lu_verify_fill() instead: a
 * diagonally dominant, non-symmetric matrix, for which LU without pivoting exists.
 * Non-symmetric on purpose: on a symmetric matrix a transposition bug could go unnoticed.
 *
 * Checks done by lu_verify_report() (all must hold for PASS):
 *   1. Residual of LAPACK's LU test routine SGET01:
 *        norm(L*U - A) / ( N * norm(A) * EPS ),  1-norm,  EPS = FLT_EPSILON / 2
 *      Pass threshold 30.0 ("Threshold value of test ratio" in LAPACK's TESTING/stest.in).
 *      This does not trust the CPU result: it checks that the GPU factors reproduce A.
 *      Sources (Reference LAPACK, commit 04bb0de):
 *        https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/TESTING/LIN/sget01.f
 *        https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/TESTING/stest.in
 *        https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/INSTALL/slamch.f
 *          (SLAMCH('Epsilon') = EPSILON(ZERO) * 0.5 with rounding = FLT_EPSILON / 2)
 *   2. No NaN/Inf in the GPU output nor in the CPU reference.
 *   3. Element-wise agreement with the CPU reference (the PolyBench algorithm):
 *        |gpu - cpu| / max(|cpu|, 1e-3) < 1e-3
 *      A consistency check, meaningful because the matrix is diagonally dominant.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LU_VERIFY_SGET01_THRESH 30.0  /* LAPACK TESTING/stest.in */
#define LU_VERIFY_REL_TOL       1e-3
#define LU_VERIFY_REL_FLOOR     1e-3

/* Diagonally dominant, non-symmetric test matrix (row-major n x n). */
static void lu_verify_fill(int n, DATA_TYPE *A) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            A[(size_t)i * n + j] = (i == j) ? (DATA_TYPE)n
                                            : (DATA_TYPE)((i * 7 + j * 13) % 17) / 17 - (DATA_TYPE)0.5;
}

/* CPU reference: the PolyBench lu kernel (Assignment#1/OpenMP/lu/lu_baseline.c), in DATA_TYPE. */
static void lu_reference(int n, DATA_TYPE *A) {
    for (int k = 0; k < n; k++) {
        for (int j = k + 1; j < n; j++)
            A[(size_t)k * n + j] /= A[(size_t)k * n + k];
        for (int i = k + 1; i < n; i++)
            for (int j = k + 1; j < n; j++)
                A[(size_t)i * n + j] -= A[(size_t)i * n + k] * A[(size_t)k * n + j];
    }
}

static long lu_count_nonfinite(int n, const DATA_TYPE *A) {
    long bad = 0;
    for (size_t idx = 0; idx < (size_t)n * n; idx++)
        if (!isfinite((double)A[idx])) bad++;
    return bad;
}

/* SGET01 residual for factors F (PolyBench convention) of the original matrix A0.
   L*U is accumulated in double. Returns INFINITY if F contains NaN/Inf. */
static double lu_sget01_ratio(int n, const DATA_TYPE *A0, const DATA_TYPE *F) {
    if (n <= 0) return 0.0;
    if (lu_count_nonfinite(n, F) > 0) return INFINITY;

    double *row     = (double *)malloc(sizeof(double) * n);  /* row i of L*U */
    double *col_res = (double *)calloc(n, sizeof(double));   /* column sums of |L*U - A0| */
    double *col_a   = (double *)calloc(n, sizeof(double));   /* column sums of |A0| */

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) row[j] = 0.0;
        /* (L*U)[i][j] = sum_{k <= min(i,j)} L[i][k] * U[k][j],
           L[i][k] = F[i][k] (k <= i), U[k][k] = 1, U[k][j] = F[k][j] (j > k) */
        for (int k = 0; k <= i; k++) {
            double l = (double)F[(size_t)i * n + k];
            row[k] += l;
            for (int j = k + 1; j < n; j++)
                row[j] += l * (double)F[(size_t)k * n + j];
        }
        for (int j = 0; j < n; j++) {
            double a = (double)A0[(size_t)i * n + j];
            col_res[j] += fabs(row[j] - a);
            col_a[j]   += fabs(a);
        }
    }

    double resid = 0.0, anorm = 0.0;  /* 1-norm = max column sum */
    for (int j = 0; j < n; j++) {
        if (col_res[j] > resid) resid = col_res[j];
        if (col_a[j] > anorm) anorm = col_a[j];
    }
    free(row); free(col_res); free(col_a);

    const double eps = FLT_EPSILON / 2.0;
    if (anorm <= 0.0) return (resid != 0.0) ? 1.0 / eps : 0.0;  /* as in sget01.f */
    return ((resid / n) / anorm) / eps;
}

/* Runs all checks and prints one line. A0 = original matrix, gpu = factors to check.
   label identifies the configuration (e.g. "B=128"). Returns 1 on PASS, 0 on FAIL. */
static int lu_verify_report(int n, const char *label, const DATA_TYPE *A0, const DATA_TYPE *gpu) {
    size_t nbytes = sizeof(DATA_TYPE) * (size_t)n * (size_t)n;
    DATA_TYPE *ref = (DATA_TYPE *)malloc(nbytes);
    memcpy(ref, A0, nbytes);
    lu_reference(n, ref);

    long bad_gpu = lu_count_nonfinite(n, gpu);
    long bad_ref = lu_count_nonfinite(n, ref);
    double r_gpu = lu_sget01_ratio(n, A0, gpu);
    double r_ref = lu_sget01_ratio(n, A0, ref);

    /* element-wise relative error; any non-finite pair counts as a mismatch */
    double max_rel = 0.0;
    long rel_bad = 0;
    for (size_t idx = 0; idx < (size_t)n * n; idx++) {
        double g = (double)gpu[idx], c = (double)ref[idx];
        if (!isfinite(g) || !isfinite(c)) { rel_bad++; continue; }
        double r = fabs(g - c) / fmax(fabs(c), LU_VERIFY_REL_FLOOR);
        if (r > max_rel) max_rel = r;
    }
    free(ref);

    int pass = bad_gpu == 0 && bad_ref == 0 && rel_bad == 0
            && r_gpu < LU_VERIFY_SGET01_THRESH && max_rel < LU_VERIFY_REL_TOL;

    printf("VERIFY n=%d %s: sget01(gpu)=%.3f sget01(cpu)=%.3f max_rel=%.3e "
           "nonfinite(gpu)=%ld nonfinite(cpu)=%ld -> %s\n",
           n, label, r_gpu, r_ref, max_rel, bad_gpu, bad_ref, pass ? "PASS" : "FAIL");
    return pass;
}

#endif /* LU_VERIFY_H */
