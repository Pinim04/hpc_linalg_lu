/*
 * Self-test of the correctness check in lu_verify.h (host only, no GPU).
 * Run with `make selftest`. Exit code 0 = every case gave the expected verdict.
 *
 * Cases:
 *   1. exact factors of a known matrix                 -> PASS, residual ~0
 *   2. the same factors with one corrupted entry       -> FAIL (residual >> 30)
 *   3. factors stored in the other LU variant          -> FAIL (catches layout bugs)
 *   4. the PolyBench rank-1 input (NaN factors)        -> FAIL (no false PASS on NaN)
 *   5. CPU reference factors of the LU_VERIFY matrix   -> PASS, n = 1, 2, 3, 5, 10, 50
 */

#include "lu.h"
#include "lu_verify.h"

static int failures = 0;

static void expect(const char *name, int got_pass, int want_pass) {
    printf("  [%s] %s: expected %s\n", got_pass == want_pass ? " ok " : "FAIL", name,
           want_pass ? "PASS" : "FAIL");
    if (got_pass != want_pass) failures++;
}

/* Packs L (lower incl. diagonal) and U (unit upper) into one matrix and builds A = L*U. */
static void make_known(int n, DATA_TYPE *F, DATA_TYPE *A) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            F[i * n + j] = (i == j) ? (DATA_TYPE)(2 + i)                     /* L diagonal */
                         : (i > j)  ? (DATA_TYPE)((i + 2 * j) % 5) / 8        /* L below    */
                                    : (DATA_TYPE)((3 * i + j) % 7) / 16;      /* U above    */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k <= (i < j ? i : j); k++)
                s += (double)F[i * n + k] * ((k == j) ? 1.0 : (double)F[k * n + j]);
            A[i * n + j] = (DATA_TYPE)s;
        }
}

int main(void) {
    const int n = 8;
    DATA_TYPE F[n * n], A[n * n], G[n * n];

    printf("lu_verify.h self-test\n");

    make_known(n, F, A);
    printf("case 1 residual = %.3f\n", lu_sget01_ratio(n, A, F));
    expect("1 exact factors", lu_verify_report(n, "case1", A, F), 1);

    memcpy(G, F, sizeof(F));
    G[2 * n + 5] += (DATA_TYPE)0.5;
    printf("case 2 residual = %.1f\n", lu_sget01_ratio(n, A, G));
    expect("2 one corrupted entry", lu_verify_report(n, "case2", A, G), 0);

    /* other variant: unit diagonal on L instead of U (what LAPACK's convention would give
       if the row-major/column-major trick were applied wrongly) */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            G[i * n + j] = (i > j) ? F[i * n + j] / F[j * n + j]                  /* L / diag */
                         : (i == j) ? F[i * n + i]                                /* pivots   */
                                    : F[i * n + j] * F[i * n + i];                /* diag * U */
    expect("3 other LU variant", lu_verify_report(n, "case3", A, G), 0);

    {
        const int m = 32;
        static DATA_TYPE R0[m * m], R[m * m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                R0[i * m + j] = ((DATA_TYPE)(i + 1) * (j + 1)) / m;   /* PolyBench init */
        memcpy(R, R0, sizeof(R));
        lu_reference(m, R);
        expect("4 rank-1 PolyBench input", lu_verify_report(m, "case4", R0, R), 0);
    }

    {
        const int sizes[] = {1, 2, 3, 5, 10, 50};
        for (int s = 0; s < 6; s++) {
            int m = sizes[s];
            DATA_TYPE *M0 = (DATA_TYPE *)malloc(sizeof(DATA_TYPE) * m * m);
            DATA_TYPE *M1 = (DATA_TYPE *)malloc(sizeof(DATA_TYPE) * m * m);
            lu_verify_fill(m, M0);
            memcpy(M1, M0, sizeof(DATA_TYPE) * m * m);
            lu_reference(m, M1);
            char name[48];
            snprintf(name, sizeof(name), "5 CPU reference factors, n=%d", m);
            expect(name, lu_verify_report(m, "case5", M0, M1), 1);
            free(M0); free(M1);
        }
    }

    printf("%s (%d unexpected verdicts)\n", failures ? "SELFTEST FAILED" : "SELFTEST OK", failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
