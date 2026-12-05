#!/bin/bash
set -euo pipefail

EXE="./lu.exe"
LIB_EXE="./lu_lib.exe"
# Block sizes for the cuBLAS/cuSOLVER version (lu_lib.cu); B=0 = one cusolverDnSgetrf call.
LIB_BS="${LIB_BS:-0 32 64 128 256 512}"
RUN_LIB="${RUN_LIB:-1}"     # RUN_LIB=0 skips everything about lu_lib
CUDA_BIN_DIR="${CUDA_HOME:-/usr/local/cuda}/bin"
if [ -z "${UTIL_DIR:-}" ]; then
    if [ -d ../utilities ]; then UTIL_DIR="../utilities"; else UTIL_DIR="../../../utilities"; fi
fi
export UTIL_DIR   # the Makefile reads it too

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

SUMMARY_CSV="results/cuda/summary.csv"
echo "dataset,reps,median_s,mean_s,min_s,max_s" > "$SUMMARY_CSV"
LIB_SUMMARY_CSV="results/cuda/summary_lu_lib.csv"
if [ "$RUN_LIB" == "1" ]; then
    echo "dataset,B,reps,median_s,mean_s,min_s,max_s" > "$LIB_SUMMARY_CSV"
fi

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

for DS in "${DATASETS[@]}"; do
    DS_FLAG=$(get_dataset_flags "$DS")
    echo " -> Evaluating $DS dataset..."

    # Correctness check on STANDARD: LU_VERIFY builds replace the PolyBench init (rank 1,
    # so the factorization breaks down) with a diagonally dominant matrix and compare the
    # GPU result element-wise with a CPU LU of the same variant.
    if [ "$DS" == "STANDARD" ]; then
        echo "LU_VERIFY checks (diagonally dominant matrix vs CPU reference)..."
        make EXT_CXXFLAGS="${DS_FLAG} -DLU_VERIFY" clean all &> /dev/null
        echo " [verify] lu.cu:       $("$EXE" 2> /dev/null | grep VERIFY || echo 'no VERIFY line')"
        if [ "$RUN_LIB" == "1" ]; then
            make -B EXERCISE=lu_lib.cu EXT_CXXFLAGS="${DS_FLAG} -DLU_VERIFY" &> /dev/null
            for B in $LIB_BS; do
                echo " [verify] lu_lib:      $("$LIB_EXE" "$B" 2> /dev/null | grep VERIFY || echo "B=$B: no VERIFY line")"
            done
        fi
    fi

    # Build with POLYBENCH_TIME (no dump) and capture --ptxas-options=-v output
    make EXT_CXXFLAGS="${DS_FLAG} -DPOLYBENCH_TIME" clean all > "results/cuda/ptxas/${DS}.txt" 2>&1

    # Optional nvprof trace + SM metrics
    if [ -n "$NVPROF_CMD" ]; then
        echo "Running nvprof summary, GPU trace, and SM metrics on $DS..."
        sudo "$NVPROF_CMD" --unified-memory-profiling off "$EXE" \
            > "results/cuda/nvprof/${DS}_summary.txt" 2>&1 || true

        sudo "$NVPROF_CMD" --unified-memory-profiling off --print-gpu-trace "$EXE" \
            > "results/cuda/nvprof/${DS}_trace.txt" 2>&1 || true

        sudo "$NVPROF_CMD" --unified-memory-profiling off --print-gpu-trace \
            --metrics "eligible_warps_per_cycle,achieved_occupancy,sm_efficiency,ipc" "$EXE" \
            > "results/cuda/nvprof/${DS}_metrics.txt" 2>&1 || true
    fi

    BG_CPU=$(measure_background_cpu)

    echo "Executing warm-up run..."
    "$EXE" &> /dev/null

    RUN_CSV="results/cuda/timings/${DS}.csv"
    echo "run,seconds" > "$RUN_CSV"

    echo "Executing $REPS timed runs..."
    for r in $(seq 1 "$REPS"); do
        T_SEC=$("$EXE" 2>&1 | grep -Eo '[0-9]+\.[0-9]+' | tail -n 1)
        echo "${r},${T_SEC}" >> "$RUN_CSV"
    done

    STATS=$(timing_stats "$RUN_CSV")
    echo "${DS},${REPS},${STATS}" >> "$SUMMARY_CSV"

    CPU_TEMP=$(( $(cat /sys/class/thermal/thermal_zone1/temp 2>/dev/null || echo 0) / 1000 ))
    GPU_TEMP=$(( $(cat /sys/class/thermal/thermal_zone2/temp 2>/dev/null || echo 0) / 1000 ))
    echo "[CUDA - $DS] | CPU Temp: ${CPU_TEMP}C | GPU Temp: ${GPU_TEMP}C | GPU Freq: $(get_gpu_freq) | Background CPU: ${BG_CPU}% | Users: $(who | wc -l)" >> env/environment_conditions_cuda.txt

    echo "[COMPLETED] $DS -> median,mean,min,max = $STATS"

    # B sweep of the cuBLAS/cuSOLVER version. One build per dataset, B is a run-time argument.
    # The time is the first stdout line (PolyBench timer); stderr is discarded.
    if [ "$RUN_LIB" == "1" ]; then
        make -B EXERCISE=lu_lib.cu EXT_CXXFLAGS="${DS_FLAG} -DPOLYBENCH_TIME" > "results/cuda/ptxas/lu_lib_${DS}.txt" 2>&1
        for B in $LIB_BS; do
            "$LIB_EXE" "$B" &> /dev/null    # warm-up
            LIB_RUN_CSV="results/cuda/timings/lu_lib_${DS}_B${B}.csv"
            echo "run,seconds" > "$LIB_RUN_CSV"
            for r in $(seq 1 "$REPS"); do
                T_SEC=$("$LIB_EXE" "$B" 2> /dev/null | head -n 1)
                echo "${r},${T_SEC}" >> "$LIB_RUN_CSV"
            done
            LIB_STATS=$(timing_stats "$LIB_RUN_CSV")
            echo "${DS},${B},${REPS},${LIB_STATS}" >> "$LIB_SUMMARY_CSV"
            echo "[COMPLETED] $DS lu_lib B=$B -> median,mean,min,max = $LIB_STATS"
        done
    fi
    echo ""
done

echo "========================================"
echo "       CUDA BENCHMARK SUMMARY"
echo "========================================"
column -t -s, "$SUMMARY_CSV" || cat "$SUMMARY_CSV"
if [ "$RUN_LIB" == "1" ]; then
    echo ""
    echo "lu_lib (cuBLAS/cuSOLVER) B sweep:"
    column -t -s, "$LIB_SUMMARY_CSV" || cat "$LIB_SUMMARY_CSV"
fi