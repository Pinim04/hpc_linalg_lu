#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"   # all paths below (Makefile, ../utilities, results/, env/) are relative to this folder

# Three implementations (all use lu_verify.h for -DLU_VERIFY):
#   lu_unblocked.cu  original unblocked kernel (div_row + rank-1 update per pivot)
#   lu.cu            tiled kernels, tile width TILE_SIZE (compile time: one build per size)
#   lu_lib.cu        cuSOLVER/cuBLAS blocked loop, block size B (run-time argument)
EXE="./lu.exe"
UNB_EXE="./lu_unblocked.exe"
LIB_EXE="./lu_lib.exe"
TILE_SIZES="${TILE_SIZES:-32 16 8}"            # tile widths for lu.cu
LIB_BS="${LIB_BS:-0 32 64 128 256 512}"        # block sizes for lu_lib.cu; B=0 = one cusolverDnSgetrf call
RUN_UNBLOCKED="${RUN_UNBLOCKED:-1}"            # 0 skips lu_unblocked.cu
RUN_TILED="${RUN_TILED:-1}"                    # 0 skips lu.cu
RUN_LIB="${RUN_LIB:-1}"                        # 0 skips lu_lib.cu
VERIFY_SMALL="${VERIFY_SMALL:-0}"              # 1 adds LU_VERIFY checks on n = 1 2 3 5 10 37 50
# Extra nvprof metrics (one line per kernel), only on these datasets: every metric pass replays each
# kernel, so EXTRALARGE would take very long. Empty = none.
NVPROF_EXTRA_DATASETS="${NVPROF_EXTRA_DATASETS-STANDARD LARGE}"
NVPROF_EXTRA_METRICS="${NVPROF_EXTRA_METRICS:-flop_count_sp,dram_utilization,l2_read_throughput,l2_write_throughput,sysmem_read_bytes,sysmem_write_bytes,gld_efficiency,gst_efficiency,gld_transactions_per_request,shared_efficiency,shared_load_transactions_per_request,global_hit_rate,stall_memory_dependency,stall_exec_dependency,stall_sync,stall_pipe_busy,stall_memory_throttle,stall_not_selected,single_precision_fu_utilization,ldst_fu_utilization,shared_utilization,issue_slot_utilization,warp_execution_efficiency,inst_executed,gld_transactions}"
SMALL_NS="1 2 3 5 10 37 50"
CUDA_BIN_DIR="${CUDA_HOME:-/usr/local/cuda}/bin"
export ARCH="${ARCH:-sm_53}"                    # GPU architecture for the Makefile: sm_53 = Jetson Nano, sm_89 = RTX 4070 laptop

# First argument is the number of repetitions if it is a number (default 10).
REPS=10

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    REPS="$1"
    shift
fi

if [ "$#" -eq 0 ]; then
    DATASETS=("MINI" "SMALL" "STANDARD" "LARGE" "EXTRALARGE")
else
    DATASETS=("$@")
fi

mkdir -p results/cuda/timings results/cuda/nvprof results/cuda/ptxas env

get_dataset_flags() {
    case "$1" in
        MINI|SMALL|LARGE|EXTRALARGE)
            echo "-D${1}_DATASET"
            ;;
        STANDARD)
            echo ""
            ;;
        *)
            echo "Unknown dataset: $1" >&2
            exit 1
            ;;
    esac
}

measure_background_cpu() {
    local c1 c2 i total=0 idle
    read -r -a c1 <<< "$(head -n 1 /proc/stat)"
    sleep 1
    read -r -a c2 <<< "$(head -n 1 /proc/stat)"
    idle=$(( (c2[4] + c2[5]) - (c1[4] + c1[5]) ))
    for i in 1 2 3 4 5 6 7 8; do
        total=$(( total + c2[i] - c1[i] ))
    done
    echo $(( total > 0 ? 100 * (total - idle) / total : 0 ))
}

get_gpu_freq() {
    cat /sys/devices/gpu.0/devfreq/57000000.gpu/cur_freq 2>/dev/null \
        || cat /sys/class/devfreq/57000000.gpu/cur_freq 2>/dev/null \
        || echo "n/a"
}

# Rebuild one implementation: build EXERCISE "EXT_CXXFLAGS" [logfile]
# On failure, print the end of the build log and stop (instead of a silent exit 2 from make).
build() {
    local log="${3:-results/cuda/build_last.txt}"
    if ! make -B EXERCISE="$1" EXT_CXXFLAGS="$2" > "$log" 2>&1; then
        echo "[ERROR] build failed: EXERCISE=$1 EXT_CXXFLAGS=\"$2\" ARCH=$ARCH (full log: $log)" >&2
        tail -n 30 "$log" >&2
        exit 1
    fi
}

# Run "$@" once untimed (separate process), then REPS times; writes run,seconds to $CSV.
# The time is the first stdout line (PolyBench timer); stderr (array dump) is discarded.
# Each program also runs an untimed warm-up factorization in-process before its timer.
timed_runs() {
    local csv="$1"; shift
    "$@" &> /dev/null
    echo "run,seconds" > "$csv"
    for r in $(seq 1 "$REPS"); do
        echo "${r},$("$@" 2> /dev/null | head -n 1)" >> "$csv"
    done
}

# Print the VERIFY line of "$@" (prefixed), record it, count PASS/FAIL.
VERIFY_LOG="results/cuda/verify.txt"
VERIFY_PASS=0
VERIFY_FAIL=0
verify_run() {
    local name="$1"; shift
    local line
    line=$("$@" 2> /dev/null | grep VERIFY || echo "VERIFY (no output) -> FAIL")
    echo " [verify] ${name}: ${line}" | tee -a "$VERIFY_LOG"
    if [[ "$line" == *"-> PASS" ]]; then VERIFY_PASS=$((VERIFY_PASS + 1)); else VERIFY_FAIL=$((VERIFY_FAIL + 1)); fi
}

# LU_VERIFY checks of every enabled implementation for the given size flags.
verify_all() {
    local size_flags="$1"
    if [ "$RUN_UNBLOCKED" == "1" ]; then
        build lu_unblocked.cu "${size_flags} -DLU_VERIFY"
        verify_run "lu_unblocked" "$UNB_EXE"
    fi
    if [ "$RUN_TILED" == "1" ]; then
        for T in $TILE_SIZES; do
            build lu.cu "${size_flags} -DLU_VERIFY -DTILE_SIZE=${T}"
            verify_run "lu" "$EXE"
        done
    fi
    if [ "$RUN_LIB" == "1" ]; then
        build lu_lib.cu "${size_flags} -DLU_VERIFY"
        for B in $LIB_BS; do
            verify_run "lu_lib" "$LIB_EXE" "$B"
        done
    fi
}

# Median, mean, min and max of the "seconds" column of a timing CSV.
timing_stats() {
    python3 - "$1" << 'EOF'
import csv, sys, statistics
vals = []
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        vals.append(float(row["seconds"]))
print(f"{statistics.median(vals):.6f},{statistics.mean(vals):.6f},{min(vals):.6f},{max(vals):.6f}")
EOF
}

check_nvcc_for_env() {
    local nvcc_bin="" ver_line=""
    if [ -x "$CUDA_BIN_DIR/nvcc" ]; then
        nvcc_bin="$CUDA_BIN_DIR/nvcc"
    elif command -v nvcc &> /dev/null; then
        nvcc_bin="$(command -v nvcc)"
    else
        echo "[WARNING] nvcc not found in '$CUDA_BIN_DIR' or PATH." >&2
        echo "nvcc version: [ERROR] not found in '$CUDA_BIN_DIR' or PATH"
        return 0
    fi

    ver_line=$("$nvcc_bin" --version 2>/dev/null | tail -n 1 || true)
    if [ -z "$ver_line" ]; then
        echo "[WARNING] Failed to read version from '$nvcc_bin --version'." >&2
        echo "nvcc version: [ERROR] failed to read version from '$nvcc_bin'"
        return 0
    fi

    echo "nvcc path: $nvcc_bin"
    echo "nvcc version: $ver_line"
}

echo "Saving environment..."
{
    echo "=== System & Board Info ==="
    uname -a
    check_nvcc_for_env
    g++ --version | head -n 1

    echo "=== CPU & GPU State ==="
    echo "Online CPUs: $(cat /sys/devices/system/cpu/online)"
    echo "CPU Governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
    echo "CPU Max freq (kHz): $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo n/a)"
    echo "GPU Cur freq (Hz): $(get_gpu_freq)"

    if command -v nvpmodel &> /dev/null; then
        nvpmodel -q 2>/dev/null | grep -i "power mode" || echo "Power mode: unknown"
    fi

    if command -v deviceQuery &> /dev/null; then
        echo "=== CUDA deviceQuery ==="
        deviceQuery || true
    elif [ -x "$CUDA_BIN_DIR/deviceQuery" ]; then
        echo "=== CUDA deviceQuery ==="
        "$CUDA_BIN_DIR/deviceQuery" || true
    fi

    echo "=== System Load at Start ==="
    uptime
    echo "=== Per-dataset Conditions ==="
} > env/environment_conditions_cuda.txt

SUMMARY_CSV="results/cuda/summary.csv"                       # lu.cu (tiled)
UNB_SUMMARY_CSV="results/cuda/summary_lu_unblocked.csv"      # lu_unblocked.cu
LIB_SUMMARY_CSV="results/cuda/summary_lu_lib.csv"            # lu_lib.cu
[ "$RUN_TILED" == "1" ]     && echo "dataset,TILE_SIZE,reps,median_s,mean_s,min_s,max_s" > "$SUMMARY_CSV"
[ "$RUN_UNBLOCKED" == "1" ] && echo "dataset,reps,median_s,mean_s,min_s,max_s" > "$UNB_SUMMARY_CSV"
[ "$RUN_LIB" == "1" ]       && echo "dataset,B,reps,median_s,mean_s,min_s,max_s" > "$LIB_SUMMARY_CSV"
: > "$VERIFY_LOG"

NVPROF_CMD=""
if command -v nvprof &> /dev/null; then
    NVPROF_CMD="nvprof"
elif [ -x "$CUDA_BIN_DIR/nvprof" ]; then
    NVPROF_CMD="$CUDA_BIN_DIR/nvprof"
fi

echo ""
echo "========================================"
echo "      PROFILING CUDA EXECUTION"
echo "========================================"
echo ""

if [ "$VERIFY_SMALL" == "1" ]; then
    echo "LU_VERIFY checks on small sizes (n = ${SMALL_NS})..."
    for SN in $SMALL_NS; do
        verify_all "-DLU_N=${SN}"
    done
    echo ""
fi

for DS in "${DATASETS[@]}"; do
    DS_FLAG=$(get_dataset_flags "$DS")
    echo " -> Evaluating $DS dataset..."

    # Correctness on STANDARD: LU_VERIFY builds (diagonally dominant matrix instead of the
    # rank-1 PolyBench init; LAPACK SGET01 residual + CPU reference, see lu_verify.h).
    if [ "$DS" == "STANDARD" ]; then
        echo "LU_VERIFY checks..."
        verify_all "${DS_FLAG}"
    fi

    BG_CPU=$(measure_background_cpu)

    # Unblocked baseline
    if [ "$RUN_UNBLOCKED" == "1" ]; then
        build lu_unblocked.cu "${DS_FLAG} -DPOLYBENCH_TIME" "results/cuda/ptxas/lu_unblocked_${DS}.txt"
        UNB_CSV="results/cuda/timings/lu_unblocked_${DS}.csv"
        timed_runs "$UNB_CSV" "$UNB_EXE"
        STATS=$(timing_stats "$UNB_CSV")
        echo "${DS},${REPS},${STATS}" >> "$UNB_SUMMARY_CSV"
        echo "[COMPLETED] $DS lu_unblocked -> median,mean,min,max = $STATS"
    fi

    # Tiled version: one build per tile size. nvprof (if available) on the first tile size.
    if [ "$RUN_TILED" == "1" ]; then
        FIRST_T=1
        for T in $TILE_SIZES; do
            build lu.cu "${DS_FLAG} -DPOLYBENCH_TIME -DTILE_SIZE=${T}" "results/cuda/ptxas/${DS}_T${T}.txt"

            # --profile-from-start off: only the timed factorization is profiled, not the warm-up
            # (the programs call cudaProfilerStart/Stop around it).
            if [ -n "$NVPROF_CMD" ] && [ "$FIRST_T" == "1" ]; then
                NVPROF=(sudo "$NVPROF_CMD" --unified-memory-profiling off --profile-from-start off)
                echo "Running nvprof summary, GPU trace, and SM metrics on $DS (TILE_SIZE=$T)..."
                "${NVPROF[@]}" "$EXE" \
                    > "results/cuda/nvprof/${DS}_summary.txt" 2>&1 || true

                "${NVPROF[@]}" --print-gpu-trace "$EXE" \
                    > "results/cuda/nvprof/${DS}_trace.txt" 2>&1 || true

                "${NVPROF[@]}" --print-gpu-trace \
                    --metrics "eligible_warps_per_cycle,achieved_occupancy,sm_efficiency,ipc" "$EXE" \
                    > "results/cuda/nvprof/${DS}_metrics.txt" 2>&1 || true

                if [[ " ${NVPROF_EXTRA_DATASETS} " == *" ${DS} "* ]]; then
                    echo "Running nvprof extra metrics on $DS (TILE_SIZE=$T)..."
                    "${NVPROF[@]}" --metrics "$NVPROF_EXTRA_METRICS" "$EXE" \
                        > "results/cuda/nvprof/${DS}_metrics_extra.txt" 2>&1 || true
                fi
            fi
            FIRST_T=0

            RUN_CSV="results/cuda/timings/${DS}_T${T}.csv"
            timed_runs "$RUN_CSV" "$EXE"
            STATS=$(timing_stats "$RUN_CSV")
            echo "${DS},${T},${REPS},${STATS}" >> "$SUMMARY_CSV"
            echo "[COMPLETED] $DS lu TILE_SIZE=$T -> median,mean,min,max = $STATS"
        done
    fi

    # Library version: one build per dataset, B is a run-time argument.
    if [ "$RUN_LIB" == "1" ]; then
        build lu_lib.cu "${DS_FLAG} -DPOLYBENCH_TIME" "results/cuda/ptxas/lu_lib_${DS}.txt"
        for B in $LIB_BS; do
            LIB_RUN_CSV="results/cuda/timings/lu_lib_${DS}_B${B}.csv"
            timed_runs "$LIB_RUN_CSV" "$LIB_EXE" "$B"
            STATS=$(timing_stats "$LIB_RUN_CSV")
            echo "${DS},${B},${REPS},${STATS}" >> "$LIB_SUMMARY_CSV"
            echo "[COMPLETED] $DS lu_lib B=$B -> median,mean,min,max = $STATS"
        done
    fi

    CPU_TEMP=$(( $(cat /sys/class/thermal/thermal_zone1/temp 2>/dev/null || echo 0) / 1000 ))
    GPU_TEMP=$(( $(cat /sys/class/thermal/thermal_zone2/temp 2>/dev/null || echo 0) / 1000 ))
    echo "[CUDA - $DS] | CPU Temp: ${CPU_TEMP}C | GPU Temp: ${GPU_TEMP}C | GPU Freq: $(get_gpu_freq) | Background CPU: ${BG_CPU}% | Users: $(who | wc -l)" >> env/environment_conditions_cuda.txt
    echo ""
done

echo "========================================"
echo "       CUDA BENCHMARK SUMMARY"
echo "========================================"
if [ "$RUN_UNBLOCKED" == "1" ]; then
    echo "lu_unblocked:"
    column -t -s, "$UNB_SUMMARY_CSV" || cat "$UNB_SUMMARY_CSV"
    echo ""
fi
if [ "$RUN_TILED" == "1" ]; then
    echo "lu (tiled), TILE_SIZE sweep:"
    column -t -s, "$SUMMARY_CSV" || cat "$SUMMARY_CSV"
    echo ""
fi
if [ "$RUN_LIB" == "1" ]; then
    echo "lu_lib (cuBLAS/cuSOLVER), B sweep:"
    column -t -s, "$LIB_SUMMARY_CSV" || cat "$LIB_SUMMARY_CSV"
    echo ""
fi
if [ $((VERIFY_PASS + VERIFY_FAIL)) -gt 0 ]; then
    echo "LU_VERIFY: ${VERIFY_PASS} PASS, ${VERIFY_FAIL} FAIL (details in ${VERIFY_LOG})"
fi