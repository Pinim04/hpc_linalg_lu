#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"   # paths below (Makefile, results/) are relative to this folder

# Do the timings depend on the input matrix? Times every implementation with the PolyBench
# input (rank 1: the factorization breaks down into NaN/Inf) and with the LU_VERIFY input
# (diagonally dominant), alternating the two builds run by run. If each pair agrees within the
# usual spread, the cuda_benchmark.sh timings (PolyBench input) are not input-dependent.
#
# Usage:  [ARCH=..] [REPS=..] [DATASETS=".."] bash ./init_compare.sh
# Output: results/cuda/init_compare.csv (dataset,impl,param,init,median_s,min_s,max_s)
#
# The LU_VERIFY builds run the O(n^3) CPU check after the timer (not timed, but slow on the
# Nano), so EXTRALARGE is not in the default DATASETS.

ARCH="${ARCH:-sm_53}"                    # sm_53 = Jetson Nano, sm_89 = RTX 4070 laptop
REPS="${REPS:-5}"
DATASETS="${DATASETS:-STANDARD LARGE}"
TILE="${TILE:-32}"                       # tile width for lu.cu
LIB_BS="${LIB_BS:-0 128}"                # block sizes for lu_lib.cu
OUT="results/cuda/init_compare.csv"

mkdir -p results/cuda
echo "dataset,impl,param,init,median_s,min_s,max_s" > "$OUT"

stats() { sort -g | awk '{v[NR]=$1} END {print v[int((NR+1)/2)] "," v[1] "," v[NR]}'; }

cleanup() { rm -f ./*.rank1.exe ./*.verify.exe t_rank1.txt t_verify.txt; }
trap cleanup EXIT

for DS in $DATASETS; do
    for impl in lu_unblocked lu lu_lib; do
        # Two builds of the same implementation, differing only in the input matrix.
        for init in rank1 verify; do
            flags="-D${DS}_DATASET -DPOLYBENCH_TIME"
            [ "$impl" = lu ] && flags="$flags -DTILE_SIZE=${TILE}"
            [ "$init" = verify ] && flags="$flags -DLU_VERIFY"
            if ! make -B ARCH="$ARCH" EXERCISE="$impl.cu" EXT_CXXFLAGS="$flags" > results/cuda/build_last.txt 2>&1; then
                echo "[ERROR] build failed: $impl.cu $flags (log: results/cuda/build_last.txt)" >&2
                tail -n 30 results/cuda/build_last.txt >&2
                exit 1
            fi
            cp "$impl.exe" "$impl.$init.exe"
        done

        params="-"
        [ "$impl" = lu ] && params="T${TILE}"
        [ "$impl" = lu_lib ] && params="$LIB_BS"
        for p in $params; do
            arg=""
            [ "$impl" = lu_lib ] && arg="$p"
            : > t_rank1.txt
            : > t_verify.txt
            for r in $(seq "$REPS"); do      # alternate the two inputs, run by run
                ./"$impl".rank1.exe  $arg 2> /dev/null | head -n 1 >> t_rank1.txt
                ./"$impl".verify.exe $arg 2> /dev/null | head -n 1 >> t_verify.txt
            done
            for init in rank1 verify; do
                echo "$DS,$impl,$p,$init,$(stats < t_$init.txt)" | tee -a "$OUT"
            done
        done
    done
done

echo "Saved to $OUT"
