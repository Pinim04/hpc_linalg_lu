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
    │   ├── lu.cu                       # CUDA implementation (host code + 2 kernels)
    │   ├── lu.h                        # Dataset sizes and DATA_TYPE (float by default)
    │   ├── Makefile                    # nvcc build, targets: all, run, profile, metrics, clean
    │   ├── cuda_benchmark.sh           # Timing + profiling pipeline (nvprof, ptxas)
    │   ├── results/cuda/               # Output of cuda_benchmark.sh
    │   │   ├── summary.csv             # median / mean / min / max per dataset
    │   │   ├── timings/                # Per-run timings
    │   │   ├── ptxas/                  # Registers / shared memory reported by ptxas
    │   │   └── nvprof/                 # nvprof summary, GPU trace and SM metrics
    │   └── env/                        # Machine/environment snapshot taken by the script
    └── utilities/                      # PolyBench runtime (polybench.c/h)
```

`results/` and `env/` are generated by the script and are git-ignored.

### Implementation

Each step `k` of the factorization is split into two kernels, launched from a host loop over `k = 0 … n-2`:

1. **`lu_div_row`** normalizes the pivot row: `A[k][j] /= A[k][k]` for `j > k` (1D grid, 256 threads per block).

2. **`lu_trailing`** updates the trailing submatrix: `A[i][j] -= A[i][k] * A[k][j]` for `i, j > k` (2D grid).

Both grids are sized for the remaining `n-k-1` rows/columns, so they shrink as `k` grows. The two kernels run in order on the default stream, which gives the dependency between steps without any host synchronization inside the loop. There is a single `cudaDeviceSynchronize()` after the last step.

### Optimizations

- **Pinned host memory instead of Unified Memory.** The host matrix is allocated with `cudaMallocHost` and copied explicitly with `cudaMemcpy`, replacing the earlier UVM version.

- **Coalesced accesses.** The default block for `lu_trailing` is `BX × BY = 64 × 1`, so a warp spans consecutive `j` in the row-major matrix. Override it at build time with `-DBX=<x> -DBY=<y>`.

- **What is timed.** The PolyBench timer wraps the whole `kernel_lu` call: host-to-device copy, all kernel launches, and the copy back.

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
make EXT_CXXFLAGS="-DLARGE_DATASET -DPOLYBENCH_TIME" clean all
./lu.exe
```

The Makefile expects CUDA in `/usr/local/cuda` (override with `CUDA_HOME=...`) and compiles for `-arch=sm_53` (Jetson Nano). Change `NVOPT` in the Makefile to target another GPU.

Useful flags (pass them via `EXT_CXXFLAGS`):

- `-D<SIZE>_DATASET` selects the problem size

- `-DPOLYBENCH_TIME` prints the execution time

- `-DPOLYBENCH_DUMP_ARRAYS` dumps the result matrix to stderr (for correctness checks)

- `-DBX=<x> -DBY=<y>` sets the block shape of `lu_trailing`

Other Makefile targets:

```sh
make run        # build and run
make profile    # nvprof summary (uses sudo)
make metrics    # nvprof GPU trace with eligible_warps_per_cycle, achieved_occupancy, sm_efficiency, ipc (uses sudo)
make clean
```

### Benchmark pipeline

```sh
cd "Assignment#2/CUDA/lu"

./cuda_benchmark.sh                    # 10 timed runs, all datasets
./cuda_benchmark.sh 20                 # 20 timed runs, all datasets
./cuda_benchmark.sh 10 SMALL LARGE    # 10 timed runs, only SMALL and LARGE
RUN_NVPROF=1 ./cuda_benchmark.sh       # also profile every dataset with nvprof
```

The first argument specifies the number of timed runs (default: 10). Any subsequent arguments select the datasets to run. If no datasets are specified, the script runs all datasets: `MINI`, `SMALL`, `STANDARD`, `LARGE` and `EXTRALARGE`.

For each selected dataset, the script:

1. Records the environment conditions, including the kernel, `nvcc` path and version, `g++` version, CPU governor and frequency, GPU frequency, `nvpmodel` power mode, `deviceQuery` output (if available), system load, temperatures and background CPU usage. The information is saved in `env/environment_conditions_cuda.txt`.

2. Compiles the CUDA program with `-DPOLYBENCH_TIME` and saves the `ptxas -v` output in `results/cuda/ptxas/<DATASET>.txt`.

3. Performs a warm-up run followed by the requested number of timed runs. The individual timings are saved in `results/cuda/timings/<DATASET>.csv`. The script also records the median, mean, minimum and maximum timings in `results/cuda/summary.csv`.

4. Checks correctness on the `STANDARD` dataset by comparing the CUDA array dump with a CPU baseline dump.

5. Runs `nvprof` on the `STANDARD` dataset by default. When `RUN_NVPROF=1` is set, it runs `nvprof` on every selected dataset. For each profiled dataset, it collects:
   - Profiling summary
   - GPU execution trace
   - SM metrics, including eligible warps per cycle, achieved occupancy, SM efficiency and IPC

   The profiling results are saved in `results/cuda/nvprof/`. These profiling runs are separate from the timed benchmark runs and should not be used as the benchmark timing results.

For the correctness check, the script compiles `lu_baseline.c` from the current directory. This file is not included in the CUDA folder, so copy it from `Assignment#1/OpenMP/lu/` into the CUDA folder before running the benchmark. If the file is missing, the script prints a warning and skips the correctness check.

**Requirements:** CUDA Toolkit (`nvcc` and `nvprof`), `g++`/`gcc`, `python3` for the statistics, and `sudo` privileges for running `nvprof`.

### Credits

The `lu` kernel and the `utilities/` runtime come from
[PolyBench/GPU-OpenMP](https://github.com/cavazos-lab/PolyBench-ACC) 1.0
(University of Delaware, Ohio State University, Louis-Noël Pouchet).

## Contributors

- Eleonora Muzzi
- Matteo Pini