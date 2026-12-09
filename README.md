# High-Performance Computing Assignments

![License](https://img.shields.io/badge/License-MIT-blue.svg)

Repository containing High-Performance Computing course assignments at **UNIMORE (2026/2027)**

## Assignment #1 - LU Decomposition (OpenMP)

### Repository layout

```
Assignment#1/
└── OpenMP/
    ├── lu/
    │   ├── lu_baseline.c               # Reference sequential PolyBench kernel
    │   ├── lu_optimized.c              # Optimized OpenMP version
    │   ├── lu.c                        # Build target (script.sh copies one of the above here)
    │   ├── lu.h                        # Dataset sizes and DATA_TYPE
    │   ├── Makefile                    # Uses ../utilities/common.mk
    │   ├── script.sh                   # Full profiling pipeline (perf, gprof, cachegrind)
    │   ├── results/                    # Output of script.sh
    │   │   ├── baseline/{perf,gprof,valgrind}/
    │   │   └── optimized/{perf,valgrind}/
    │   ├── env/                        # Machine/environment snapshot taken by script.sh
    │   └── deprecated_versions_results/  # Measurements from earlier versions
    └── utilities/                      # PolyBench runtime (polybench.c/h) and build rules
```

### Optimizations

`lu_optimized.c` takes a different path depending on the problem size:

- **`N <= 128` (MINI, SMALL):** stays sequential. `A[k][k]` and `A[i][k]` are
  hoisted into scalars and the inner `j` loops use `#pragma omp simd`. At these
  sizes, thread overhead would cost more than it saves.

- **`N > 128` (STANDARD, LARGE, EXTRALARGE):** one `omp parallel` region wraps
  the entire `k` loop, so the threads are created only once. The row
  normalization uses `omp for simd schedule(static)`. The trailing-submatrix
  update uses `omp for schedule(static)` over `i`, with an inner `simd` loop.

  **Why `static` and not `guided`:** the work shrinks only across `k`. For a
  given `k`, every row `i > k` has the same length (`n-k-1`), so each `i` loop
  is already evenly balanced. `guided` balances nothing here and adds
  chunk-handout overhead at every `k` step. `static` also tends to give each
  thread the same rows in consecutive `k` steps, which helps cache reuse.
  `guided` only helps when cores run at different speeds, like the P/E cores
  on hybrid Intel CPUs, not on the Jetson Nano's four identical A57 cores. The
  guided-schedule results are kept in `results/*_guided/` for comparison.

### Dataset sizes

| DATASET   | N              | MATRIX SIZE (double) | FITS IN       |
| :---       | :---           | :---        | :---          |
| `MINI`       | 32             | 8 KB        | _L1 (32 KB)_    |
| `SMALL`      | 128            | 128 KB      | _L2 (2 MB)_     |
| `STANDARD`   | 1024 (default) | 8 MB        | _DRAM only_     |
| `LARGE`      | 2000           | 32 MB       | _DRAM only_     |
| `EXTRALARGE` | 4000           | 128 MB      | _DRAM only_     |

### Building and running manually

```sh
cd OpenMP/lu
cp lu_optimized.c lu.c
make OPT="-O2 -g -fopenmp" EXT_CFLAGS="-DLARGE_DATASET -DPOLYBENCH_TIME" clean all
OMP_NUM_THREADS=4 ./lu_acc
```

Useful PolyBench flags (pass them via `EXT_CFLAGS`):

- `-D<SIZE>_DATASET` selects the problem size

- `-DPOLYBENCH_TIME` prints the kernel execution time

- `-DPOLYBENCH_DUMP_ARRAYS` dumps the result matrix to stderr (for correctness checks)

### Profiling pipeline

```sh
cd OpenMP/lu
./script.sh                 # all datasets
./script.sh SMALL LARGE     # only the selected ones
```

The script runs the baseline and then the optimized version. For each one it:

1. Saves the environment (kernel, gcc version, `OMP_NUM_THREADS`, CPU
   frequency, thermals, cache hierarchy) to `env/environment_conditions.txt`.

2. Does a warm-up run, then runs `perf stat -r 10` (cycles, instructions,
   branches, cache and L1-dcache events) on every dataset, writing to
   `results/<version>/perf/<DATASET>.txt`.

3. On **SMALL** checks correctness by diffing the baseline and optimized array dumps and runs Valgrind cachegrind + `cg_annotate`.

4. On **STANDARD** checks correctness by diffing the baseline and optimized array dumps and, for the baseline version only, produces a gprof flat profile.

Requirements: `gcc` with OpenMP support, `perf`, `valgrind`, `gprof`. If
`perf` isn't found, the script tries `module load perf/1.0`, for HPC clusters.

## Assignment #2 - LU Decomposition (CUDA)

### Repository layout

```
Assignment#2/
└── CUDA/
    ├── lu/
    │   ├── lu_unblocked.cu             # Unblocked kernels: one pivot per step (baseline)
    │   ├── lu.cu                       # Tiled kernels, tile width TILE_SIZE
    │   ├── lu_lib.cu                   # Blocked LU as a host loop over cuSOLVER/cuBLAS calls
    │   ├── lu_verify.h                 # Shared correctness check (-DLU_VERIFY)
    │   ├── test_lu_verify.cpp          # Self-test of the check (make selftest)
    │   ├── lu.h                        # Dataset sizes and DATA_TYPE (float by default)
    │   ├── Makefile                    # nvcc build, targets: all, run, profile, metrics, selftest, clean
    │   ├── cuda_benchmark.sh           # Correctness + timing + profiling pipeline
    │   ├── init_compare.sh             # Timing with the PolyBench vs the LU_VERIFY input matrix
    │   ├── results/cuda/               # Output of cuda_benchmark.sh
    │   │   ├── summary.csv             # lu.cu: median / mean / min / max per dataset and TILE_SIZE
    │   │   ├── summary_lu_unblocked.csv
    │   │   ├── summary_lu_lib.csv      # per dataset and block size B
    │   │   ├── verify.txt              # LU_VERIFY result lines
    │   │   ├── timings/                # Per-run timings
    │   │   ├── ptxas/                  # Build logs with registers / shared memory reported by ptxas
    │   │   ├── init_compare.csv        # Output of init_compare.sh
    │   │   └── nvprof/                 # nvprof summary, GPU trace, SM metrics, extra metrics
    │   └── env/                        # Machine/environment snapshot taken by the script
    └── utilities/                      # PolyBench runtime (polybench.c/h)
```

`results/` and `env/` are generated by the script and are git-ignored.

All three implementations compute the same factorization as the PolyBench kernel, in place and without pivoting: `L` is the lower triangle **including** the diagonal, `U` the strictly upper triangle with an implied unit diagonal (row `k` is divided by the pivot).

### Implementations

#### `lu_unblocked.cu`: one pivot per step

Each step `k` of the factorization is split into two kernels, launched from a host loop over `k = 0 … n-2`:

1. **`lu_div_row`** normalizes the pivot row: `A[k][j] /= A[k][k]` for `j > k` (1D grid, 256 threads per block).

2. **`lu_trailing`** updates the trailing submatrix: `A[i][j] -= A[i][k] * A[k][j]` for `i, j > k` (2D grid).

Both grids are sized for the remaining `n-k-1` rows/columns, so they shrink as `k` grows. The two kernels run in order on the default stream, which gives the dependency between steps without any host synchronization inside the loop. There is a single `cudaDeviceSynchronize()` after the last step. Each element of the trailing matrix is read and written once per pivot for 2 flops, so this version is limited by memory bandwidth.

Optimizations:

- **Pinned host memory instead of Unified Memory.** The host matrix is allocated with `cudaMallocHost` and copied explicitly with `cudaMemcpy`, replacing the earlier UVM version.

- **Coalesced accesses.** The default block for `lu_trailing` is `BX × BY = 64 × 1`, so a warp spans consecutive `j` in the row-major matrix. Override it at build time with `-DBX=<x> -DBY=<y>`.

#### `lu.cu`: tiled kernels

Per tile step `k` (tile width `TILE_SIZE`, default 16):

1. **`lu_diagonal_tile`** (one block of `TILE_SIZE × TILE_SIZE` threads) loads the diagonal tile into shared memory and factorizes it there, one thread per element, with a `__syncthreads()` after the row division and after the update of each pivot step.
2. **`lu_row_panel_tiles`** (one block of `TILE_SIZE` threads per tile) computes the tiles to the right of the diagonal tile, one thread per column.
3. **`lu_col_panel_tiles`** (one block of `TILE_SIZE` threads per tile) computes the tiles below it, one thread per row.
4. **`lu_trailing_tiles`** (`TILE_SIZE × TILE_SIZE` threads per block) updates the trailing matrix, one element per thread, with `TILE_SIZE` terms per element instead of one. Each block first copies the pieces of the L and U panels it needs into shared memory (`sL`, `sU`).

The 2D blocks are always `TILE_SIZE × TILE_SIZE`, because the shared-memory arrays have that size and kernels 1 and 4 need one thread per tile element. `TILE_SIZE` must therefore be between 1 and 32 (at most 1024 threads per block); the build stops with an `#error` otherwise.

#### `lu_lib.cu`: blocked LU over cuSOLVER and cuBLAS

A host loop over library calls, with the block size `B` as a run-time argument (`./lu_lib.exe B`). Per block step `k`, with `kb = min(B, n-k)` and `t = n-k-kb`:

1. `cusolverDnSgetrf` factorizes the panel (the `(n-k) × kb` strip from the diagonal block down) without pivoting (`devIpiv = NULL`).
2. `cublasStrsm` (left, lower, unit diagonal) computes the block row to the right of the panel.
3. `cublasSgemm` updates the trailing `t × t` matrix (`alpha = -1`, `beta = 1`).

`B = 0` makes a single `cusolverDnSgetrf` call on the whole matrix (the library's own reference); `B >= n` gives a single panel.

This is the blocked loop of Reference LAPACK's [`SGETRF`](https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/SRC/sgetrf.f) ("the right-looking Level 3 BLAS version of the algorithm") without the row interchanges, which is the structure of MAGMA's [`magma_sgetrf_nopiv_gpu`](https://github.com/icl-utk-edu/magma/blob/v2.10.0/src/zgetrf_nopiv_gpu.cpp). The B sweep follows the block-size tuning of Volkov & Demmel, [LAPACK Working Note 202](https://netlib.org/lapack/lawnspdf/lawn202.pdf) §5.

cuBLAS and cuSOLVER use column-major storage, so they see the row-major PolyBench buffer as `Aᵀ`. Since `Aᵀ = Uᵀ·Lᵀ` and the LU factorization without pivoting is unique, the libraries' convention (unit diagonal on `L`) applied to `Aᵀ` gives exactly the PolyBench convention (unit diagonal on `U`) for `A`, in place and without any transposition. This only holds without pivoting.

### Correctness check (`-DLU_VERIFY`)

PolyBench initializes `A[i][j] = (i+1)(j+1)/n`, a rank-1 matrix: the pivot at step 1 is zero, so most of the output is NaN (a single `cusolverDnSgetrf` call detects the zero pivot and reports `info = 2`). Timings with this input are still valid, but correctness has to be checked on a different matrix.

With `-DLU_VERIFY`, every implementation uses `lu_verify.h`:

- The input is a diagonally dominant, non-symmetric matrix (LU without pivoting exists; non-symmetric so that a transposition bug cannot go unnoticed).
- **Main check:** the residual of LAPACK's LU test routine [`SGET01`](https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/TESTING/LIN/sget01.f), `norm(L*U - A) / (N * norm(A) * EPS)` (1-norm, `EPS = FLT_EPSILON / 2` as in [`SLAMCH`](https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/INSTALL/slamch.f)), must be below 30, LAPACK's threshold in [`TESTING/stest.in`](https://github.com/Reference-LAPACK/lapack/blob/04bb0de13aaf9eb7b140c9b7d13d30443e9c1f8d/TESTING/stest.in). It checks that the GPU factors reproduce `A`, without treating the CPU result as the truth.
- No NaN/Inf in the GPU output or in the CPU reference.
- Element-wise agreement with a CPU reference (the PolyBench kernel), relative error below `1e-3`.

Each run prints one line, for example:

```
VERIFY n=1024 B=128: sget01(gpu)=0.006 sget01(cpu)=0.081 max_rel=3.082e-05 nonfinite(gpu)=0 nonfinite(cpu)=0 -> PASS
```

`make selftest` checks the check itself on the CPU: exact factors pass, a corrupted entry, the other LU variant and the NaN output of the rank-1 input fail.

### What is timed

The PolyBench timer wraps the whole `kernel_lu` call: host-to-device copy, all kernel or library calls, and the copy back. Library handles and the cuSOLVER workspace are created before the timer.

Every program runs one **untimed warm-up factorization** on a copy of the input before the timer. Without it, the first library calls of each process include a one-time start-up cost (module loading and library initialization, about 30–40 ms on an RTX 4070 laptop), which is larger than the whole factorization at `N = 1024`. The same policy applies to all three implementations. Build with `-DLU_NO_WARMUP` to measure the first run instead.

The timed call is also wrapped in `cudaProfilerStart()` / `cudaProfilerStop()` (outside the timer). With `nvprof --profile-from-start off`, as used by the script and the Makefile, only the timed factorization is profiled and the warm-up is left out (NVIDIA [Profiler User's Guide](https://docs.nvidia.com/cuda/profiler-users-guide/index.html#focused-profiling), "Focused Profiling"). Without that flag, nvprof records both factorizations.

### Dataset sizes

Same `N` as Assignment #1, but `DATA_TYPE` defaults to `float` here, so the matrices take half the space.

| DATASET | N | MATRIX SIZE (float) | FITS IN |
| :--- | :--- | :--- | :--- |
| `MINI` | 32 | 4 KB | *L1 cache (24 KB, capacity-wise)* |
| `SMALL` | 128 | 64 KB | *L2 cache (256 KB)* |
| `STANDARD` | 1024 (default) | 4 MB | *Global memory (exceeds L2)* |
| `LARGE` | 2000 | 16 MB | *Global memory (exceeds L2)* |
| `EXTRALARGE` | 4000 | 64 MB | *Global memory (exceeds L2)* |

**Note:** All matrices are allocated in GPU global memory, backed by the Jetson Nano's shared LPDDR4 RAM. The `FITS IN` column indicates whether the entire matrix **could fit** within the specified cache based on capacity *alone*; it does **not** guarantee that the matrix will actually be cached. Global-memory accesses use the GPU's cache hierarchy according to the default caching policies of the Maxwell architecture.

### Building and running manually

```sh
cd "Assignment#2/CUDA/lu"
make ARCH=sm_53 EXT_CXXFLAGS="-DLARGE_DATASET -DPOLYBENCH_TIME"                        # lu.cu
make ARCH=sm_53 EXERCISE=lu_unblocked.cu EXT_CXXFLAGS="-DLARGE_DATASET -DPOLYBENCH_TIME"
make ARCH=sm_53 EXERCISE=lu_lib.cu EXT_CXXFLAGS="-DLARGE_DATASET -DPOLYBENCH_TIME"
./lu.exe
./lu_unblocked.exe
./lu_lib.exe 128            # block size B (0 = single cusolverDnSgetrf call)
```

`ARCH` selects the GPU architecture: `sm_53` for the Jetson Nano (CUDA 10.2), `sm_89` (Makefile default) for an RTX 40-series laptop. The benchmark script defaults to `sm_53` instead. CUDA 12 and later cannot target `sm_53`. The Makefile expects CUDA in `/usr/local/cuda` (override with `CUDA_HOME=...`) and links cuBLAS and cuSOLVER only for `EXERCISE=lu_lib.cu`. Add `-B` (or `make clean`) when you change the flags: objects are not rebuilt when only the flags change.

Useful flags (pass them via `EXT_CXXFLAGS`):

- `-D<SIZE>_DATASET` selects the problem size; `-DLU_N=<n>` sets any size (do not use `-DN=<n>`: `cusolverDn.h` has parameters named `N`)

- `-DPOLYBENCH_TIME` prints the execution time

- `-DLU_VERIFY` runs the correctness check described above

- `-DLU_NO_WARMUP` disables the untimed warm-up run

- `-DTILE_SIZE=<t>` sets the tile width of `lu.cu` (1 to 32)

- `-DBX=<x> -DBY=<y>` sets the block shape of the trailing-update kernel of `lu_unblocked.cu` (`lu.cu` always uses `TILE_SIZE × TILE_SIZE` blocks)

- `-DPOLYBENCH_DUMP_ARRAYS` dumps the result matrix to stderr

Other Makefile targets:

```sh
make run        # build and run
make profile    # nvprof summary of the timed factorization (uses sudo)
make metrics    # nvprof GPU trace with eligible_warps_per_cycle, achieved_occupancy, sm_efficiency, ipc (uses sudo)
make selftest   # host-only self-test of lu_verify.h
make clean
```

### Benchmark pipeline

#### Usage

```sh
[VAR=value ...] bash ./cuda_benchmark.sh [REPS] [DATASET ...]
```

- `REPS`: number of timed runs per configuration, if the first argument is a number (default: 10).
- `DATASET`: one or more of `MINI`, `SMALL`, `STANDARD`, `LARGE`, `EXTRALARGE`. With none given, the script runs all five.
- The script moves to its own folder first, so it can be launched from anywhere (for example `bash "Assignment#2/CUDA/lu/cuda_benchmark.sh"` from the repository root). The executables, `results/` and `env/` are always created in `Assignment#2/CUDA/lu/`.

Options are environment variables, set in front of the command:

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `ARCH` | `sm_53` | GPU architecture passed to the Makefile (`sm_53` = Jetson Nano, `sm_89` = RTX 4070 laptop) |
| `CUDA_HOME` | `/usr/local/cuda` | CUDA installation (`nvcc`, `nvprof`, `deviceQuery`) |
| `TILE_SIZES` | `32 16 8` | tile widths for `lu.cu` (one build each); nvprof profiles the first one |
| `LIB_BS` | `0 32 64 128 256 512` | block sizes for `lu_lib.cu` (`0` = one `cusolverDnSgetrf` call) |
| `RUN_UNBLOCKED`, `RUN_TILED`, `RUN_LIB` | `1` | set to `0` to skip `lu_unblocked.cu`, `lu.cu` or `lu_lib.cu` |
| `VERIFY_SMALL` | `0` | `1` adds `LU_VERIFY` checks for `n = 1, 2, 3, 5, 10, 37, 50` |
| `NVPROF_EXTRA_DATASETS` | `STANDARD LARGE` | datasets that also get the extra nvprof metrics; empty (`NVPROF_EXTRA_DATASETS=`) for none |
| `NVPROF_EXTRA_METRICS` | see the script | comma-separated nvprof metric list for that run |

#### Running on the Jetson Nano

`sm_53` is the default, so no `ARCH` is needed:

```sh
cd "Assignment#2/CUDA/lu"

# 1. Quick check: correctness on small sizes and STANDARD, 2 timed runs
VERIFY_SMALL=1 bash ./cuda_benchmark.sh 2 MINI STANDARD

# 2. Full benchmark: 10 timed runs, all datasets, all three implementations
bash ./cuda_benchmark.sh

# Over ssh, keep it running after logout and keep the console output
nohup bash ./cuda_benchmark.sh > benchmark.log 2>&1 &
tail -f benchmark.log
```

Step 1 should end with `LU_VERIFY: N PASS, 0 FAIL`. Copy `results/` and `env/` off the board after step 2, because the next run overwrites them (see below).

#### More examples

```sh
bash ./cuda_benchmark.sh 20                                 # 20 timed runs, all datasets
bash ./cuda_benchmark.sh 10 SMALL LARGE                     # 10 timed runs, only SMALL and LARGE
bash ./cuda_benchmark.sh LARGE                              # default 10 runs, only LARGE
TILE_SIZES="16 32" LIB_BS="0 128" bash ./cuda_benchmark.sh 10 EXTRALARGE
RUN_UNBLOCKED=0 RUN_TILED=0 bash ./cuda_benchmark.sh 5      # only lu_lib.cu, B sweep
ARCH=sm_89 bash ./cuda_benchmark.sh 3 STANDARD              # on the RTX 4070 laptop
```

The script:

1. Records the environment conditions, including the kernel, `nvcc` path and version, `g++` version, CPU governor and frequency, GPU frequency, `nvpmodel` power mode, `deviceQuery` output (if available), system load, temperatures and background CPU usage. The information is saved in `env/environment_conditions_cuda.txt`.

2. On the `STANDARD` dataset (and on the small sizes with `VERIFY_SMALL=1`), builds every configuration with `-DLU_VERIFY` and runs the correctness check. The result lines go to `results/cuda/verify.txt` and a PASS/FAIL count is printed at the end.

3. For each dataset and implementation, compiles with `-DPOLYBENCH_TIME` (build log with the `ptxas -v` output in `results/cuda/ptxas/`), performs a warm-up run followed by the requested number of timed runs, and saves the individual timings in `results/cuda/timings/` and the median, mean, minimum and maximum in the summary CSV of that implementation.

4. If `nvprof` is available, profiles `lu.cu` (first tile size of `TILE_SIZES`, T = 32 by default) on every dataset: profiling summary, GPU execution trace, and SM metrics (eligible warps per cycle, achieved occupancy, SM efficiency, IPC), saved in `results/cuda/nvprof/<DATASET>_{summary,trace,metrics}.txt`. All nvprof runs use `--profile-from-start off`, so they cover only the timed factorization (see "What is timed"). These runs are separate from the timed runs and should not be used as timing results.

5. On the datasets in `NVPROF_EXTRA_DATASETS` (STANDARD and LARGE by default), runs nvprof once more with the extra metrics, one line per kernel (min / max / avg), saved in `results/cuda/nvprof/<DATASET>_metrics_extra.txt`. Every metric pass replays each kernel, so this is limited to the datasets where it stays fast. The default list covers:
   - floating-point work and memory traffic: `flop_count_sp`, `l2_read_throughput`, `l2_write_throughput`;
   - memory access efficiency: `gld_efficiency`, `gst_efficiency`, `shared_efficiency`, `shared_load_transactions_per_request` (above 1 = shared-memory bank conflicts);
   - why warps wait: `stall_memory_dependency`, `stall_exec_dependency`, `stall_sync` (`__syncthreads()`), `stall_pipe_busy`, `stall_memory_throttle`, `stall_not_selected`;
   - unit usage: `single_precision_fu_utilization`, `ldst_fu_utilization`, `shared_utilization`, `issue_slot_utilization`, `warp_execution_efficiency`.
   - totals per kernel: `inst_executed` (instructions) and `gld_transactions` (global load transactions), to compare the tile sizes.

   All of them are in the metric list of the Jetson Nano (`nvprof --query-metrics`). `dram_utilization`, `sysmem_read_bytes`/`sysmem_write_bytes`, `gld_transactions_per_request` and `global_hit_rate` are on that list too, but gave no usable values on the Nano (the same or zero for every kernel), so they are left out. There is no direct DRAM throughput metric.

A run overwrites the summary CSVs, `verify.txt` and `env/environment_conditions_cuda.txt`, also when it covers only some datasets.

**Requirements:** CUDA Toolkit (`nvcc`, cuBLAS, cuSOLVER; `nvprof` optional), `g++`, `python3` for the statistics, and `sudo` privileges for running `nvprof`.

### Input matrix check (`init_compare.sh`)

The benchmark times the PolyBench input, which is rank 1: the factorization breaks down and fills the matrix with NaN/Inf. `init_compare.sh` checks whether that changes the timings. It builds every implementation twice, with the PolyBench input and with the `LU_VERIFY` input (diagonally dominant), and runs the two builds alternately:

```sh
cd "Assignment#2/CUDA/lu"
bash ./init_compare.sh                                   # STANDARD and LARGE, 5 runs per build (Jetson Nano)
REPS=10 DATASETS="STANDARD" bash ./init_compare.sh
ARCH=sm_89 bash ./init_compare.sh                        # on the RTX 4070 laptop
```

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `ARCH` | `sm_53` | GPU architecture passed to the Makefile |
| `REPS` | `5` | timed runs per build |
| `DATASETS` | `STANDARD LARGE` | datasets to compare |
| `TILE` | `32` | tile width for `lu.cu` |
| `LIB_BS` | `0 128` | block sizes for `lu_lib.cu` |

The result is `results/cuda/init_compare.csv` (`dataset,impl,param,init,median_s,min_s,max_s`, `init` = `rank1` or `verify`). If each pair agrees within the usual run-to-run spread, the benchmark timings do not depend on the input. The `LU_VERIFY` builds run the O(n³) CPU check after the timer (not timed, but slow on the Nano), so `EXTRALARGE` is not in the default list.

### Credits

The `lu` kernel and the `utilities/` runtime come from
[PolyBench/GPU-OpenMP](https://github.com/cavazos-lab/PolyBench-ACC) 1.0
(University of Delaware, Ohio State University, Louis-Noël Pouchet).

`lu_lib.cu` follows the structure of Reference LAPACK's `SGETRF` and MAGMA's `magma_sgetrf_nopiv_gpu` (links above) and uses NVIDIA's cuSOLVER and cuBLAS; the API usage follows NVIDIA's [cuSOLVER getrf example](https://github.com/NVIDIA/CUDALibrarySamples/blob/0d3f70c8e5600998cec8107b085261264bd1879e/cuSOLVER/getrf/cusolver_getrf_example.cu). The correctness check uses the residual and threshold of the Reference LAPACK test suite.

## Contributors

- Eleonora Muzzi
- Matteo Pini