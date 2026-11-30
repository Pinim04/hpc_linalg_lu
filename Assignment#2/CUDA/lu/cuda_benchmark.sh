#!/bin/bash
set -euo pipefail

EXE="./lu.exe"
BASELINE_SRC="lu_baseline.c"
BASELINE_REF="./lu_baseline_ref"
BASELINE_DUMP="./baseline_dump.txt"
CUDA_DUMP="./cuda_dump.txt"
CUDA_BIN_DIR="${CUDA_HOME:-/usr/local/cuda}/bin"
UTIL_DIR="${UTIL_DIR:-../../../utilities}"
REPS=${1:-10}
shift || true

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

generate_baseline_dump() {
    if [ ! -f "$BASELINE_SRC" ]; then
        echo " [WARNING] $BASELINE_SRC not found; skipping baseline dump creation."
        return 1
    fi

    echo "Generating temporary baseline dump in $PWD..."
    gcc -O2 -I. -I"$UTIL_DIR" "$UTIL_DIR/polybench.c" "$BASELINE_SRC" \
        -DPOLYBENCH_DUMP_ARRAYS -lm -o "$BASELINE_REF"
    "$BASELINE_REF" 2> "$BASELINE_DUMP" > /dev/null
    rm -f "$BASELINE_REF"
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

    # Correctness check on STANDARD using temporary local dumps, then delete both
    if [ "$DS" == "STANDARD" ]; then
        if generate_baseline_dump; then
            echo "Building CUDA binary with POLYBENCH_DUMP_ARRAYS for correctness check..."
            make EXT_CXXFLAGS="${DS_FLAG} -DPOLYBENCH_DUMP_ARRAYS" clean all &> /dev/null
            "$EXE" 2> "$CUDA_DUMP" > /dev/null

            if diff -u "$BASELINE_DUMP" "$CUDA_DUMP" > /dev/null; then
                echo " [OK] Output matches baseline dump!"
            else
                echo " [WARNING] Output differs from baseline dump!"
            fi
        fi
        rm -f "$BASELINE_DUMP" "$CUDA_DUMP" "$BASELINE_REF"
    fi

    # Build with POLYBENCH_TIME (no dump) and capture --ptxas-options=-v output
    make EXT_CXXFLAGS="${DS_FLAG} -DPOLYBENCH_TIME" clean all > "results/cuda/ptxas/${DS}.txt" 2>&1

    # Optional nvprof trace + SM metrics
    if [ -n "$NVPROF_CMD" ] && { [ "$DS" == "STANDARD" ] || [ "${RUN_NVPROF:-0}" == "1" ]; }; then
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

    STATS=$(python3 - "$RUN_CSV" << 'EOF'
import csv, sys, statistics
vals = []
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        vals.append(float(row["seconds"]))
print(f"{statistics.median(vals):.6f},{statistics.mean(vals):.6f},{min(vals):.6f},{max(vals):.6f}")
EOF
)
    echo "${DS},${REPS},${STATS}" >> "$SUMMARY_CSV"

    CPU_TEMP=$(( $(cat /sys/class/thermal/thermal_zone1/temp 2>/dev/null || echo 0) / 1000 ))
    GPU_TEMP=$(( $(cat /sys/class/thermal/thermal_zone2/temp 2>/dev/null || echo 0) / 1000 ))
    echo "[CUDA - $DS] | CPU Temp: ${CPU_TEMP}C | GPU Temp: ${GPU_TEMP}C | GPU Freq: $(get_gpu_freq) | Background CPU: ${BG_CPU}% | Users: $(who | wc -l)" >> env/environment_conditions_cuda.txt

    echo "[COMPLETED] $DS -> median,mean,min,max = $STATS"
    echo ""
done

echo "========================================"
echo "       CUDA BENCHMARK SUMMARY"
echo "========================================"
column -t -s, "$SUMMARY_CSV" || cat "$SUMMARY_CSV"