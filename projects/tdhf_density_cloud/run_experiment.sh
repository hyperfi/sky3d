#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir="$project/../../Code"
runs="${1:-$project/runs/static-study}"
mkdir -p -- "$(dirname -- "$runs")"
mkdir -- "$runs"
runs=$(cd -- "$runs" && pwd)

mkdir "$runs/build"
cp "$source_dir/"*.f90 "$source_dir/"{Makefile,forces.data,fftw3.f} "$runs/build/"
make -C "$runs/build" omp > "$runs/build/build.log" 2>&1

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1

run_case() (
    nucleus="$1"
    mkdir "$runs/$nucleus"
    cp "$project/inputs/hf-$nucleus.in" "$runs/$nucleus/for005"
    cd "$runs/$nucleus"
    "$runs/build/sky3d.omp" > sky3d.log 2>&1
    printf '%s: ' "$nucleus"
    grep 'Static convergence criterion met' sky3d.log
    test -s state.tdhf
)

# Each independent run uses a distinct working directory.
pids=()
for nucleus in 8be 16o 20ne; do
    run_case "$nucleus" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
run_case 8be-fine &
wait "$!" || status=1
exit "$status"
