#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$project/../.." && pwd)
cpu=$(realpath -e -- "${1:?usage: run_excitation.sh CPU_EXE TDHF_EXE [NEW_RUN_DIR]}")
tdhf=$(realpath -e -- "${2:?usage: run_excitation.sh CPU_EXE TDHF_EXE [NEW_RUN_DIR]}")
runs="${3:-$project/runs/excitation}"
mkdir -p -- "$(dirname -- "$runs")"
mkdir -- "$runs"
runs=$(cd -- "$runs" && pwd)

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir "$runs/hf"
sed 's/nx=40, ny=40, nz=40, dx=0.6, dy=0.6, dz=0.6/nx=32, ny=32, nz=32, dx=0.75, dy=0.75, dz=0.75/' \
    "$project/inputs/hf-16o.in" > "$runs/hf/for005"
(
    cd "$runs/hf"
    "$cpu" > sky3d.log 2>&1
    grep 'Static convergence criterion met' sky3d.log
    test -s state.tdhf
)

git -C "$repo" rev-parse HEAD > "$runs/source-revision.txt"
sha256sum "$cpu" "$tdhf" "$runs/hf/state.tdhf" > "$runs/input-sha256.txt"

for run in control is0 is2 is0-negative; do
    mkdir "$runs/$run"
    (
        cd "$runs/$run"
        cat > for005 <<'EOF'
&files wffile='state.tdhf' /
&force name='Sly5', pairing='NONE' /
&main tcoul=T, mprint=10, mplot=10, mrest=4000, writeselect='r',
 imode=2, tfft=T, nof=1 /
&grid nx=32, ny=32, nz=32, dx=0.75, dy=0.75, dz=0.75, periodic=F /
&dynamic nt=4000, dt=0.2, mxpact=8, texternal=T /
EOF
        case "$run" in
            control)      amplitude=0.0; multipole=0 ;;
            is0)          amplitude=0.002; multipole=0 ;;
            is2)          amplitude=0.002; multipole=2 ;;
            is0-negative) amplitude=-0.002; multipole=0 ;;
        esac
        cat >> for005 <<EOF
&extern ipulse=0, isoext=0, L_val=$multipole, M_val=0, ampl_ext=$amplitude,
 radext=200.0, widext=1.0, textfield_periodic=F /
&fragments filename='../hf/state.tdhf', fix_boost=T, fcent(1,1)=0,0,0 /
EOF
        "$tdhf" > sky3d.log 2>&1
        test -s 004000.tdd
        test -s state.tdhf
        printf '%s reached 800 fm/c\n' "$run"
    )
done
