#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cpu=$(realpath -e -- "${1:?usage: run_overlap.sh SKY3D_CPU [NEW_RUN_DIR] [CARBON_EXECUTABLE]}")
runs="${2:-$project/runs/overlap-adaptive}"
carbon=$(realpath -e -- "${3:-$cpu}")
mkdir -p -- "$(dirname -- "$runs")"
mkdir -- "$runs"
runs=$(cd -- "$runs" && pwd)

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
sha256sum "$cpu" "$carbon" > "$runs/executable-sha256.txt"

prepare() (
    mkdir "$runs/$1"
    cd "$runs/$1"
    cp "$project/inputs/hf-$1.in" for005
    "$2" > sky3d.log 2>&1
    printf '%s: ' "$1"
    grep 'Static convergence criterion met' sky3d.log
    test -s state.tdhf
)

prepare 4he "$cpu"
prepare 12c "$carbon"
prepare 12c-oblate "$carbon"
