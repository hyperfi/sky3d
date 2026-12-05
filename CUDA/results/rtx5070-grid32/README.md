# 32-point derivative kernel and 32³ spin pairing

Before this change, 32³ grids used the generic cuFFT derivative path on all
three axes, and the paired-spin Hamiltonian update was limited to 36³ and
40³. In the [200 fm/c sweep](../rtx5070-crossover-200/README.md), tin-120
took longer on 32³ than on 36³, which has 42% more grid points.

The change adds `derivative32`, a fused in-warp 32-point Fourier derivative.
It uses a 4 × 8 Cooley-Tukey factorization: four lanes per line and eight
values per lane, with FP64 twiddle factors between the stages. Eight
adjacent lines share a warp, so strided Y and Z lines are read and written
in place, without packing, unpacking or a separate spectral-scaling kernel.
It handles X, Y and Z, plain and accumulating output, and first and second
derivatives. Any axis of length 32 uses it, including rectangular grids.
Cubic 32³ grids also use the existing paired-spin update.

## Timings

The tests used an Intel Core Ultra 7 265K and a GeForce RTX 5070 under WSL2,
CUDA 13.0 with `sm_120`. Each job evolves the sweep's own CPU-prepared 32³
checkpoint for 1,000 steps at 0.2 fm/c, with the sweep's unchanged input.
Baseline and candidate builds alternated in ABBA order, with eight host
threads and CUDA graphs. The baseline was built from a clean snapshot of
`c114155`.

| Nucleus | Baseline GPU (s) | New GPU (s) | Wall time saved |
| --- | ---: | ---: | ---: |
| Tin-120 | 200.16 | 137.46 | 31.3% |
| Lead-208 | 236.80 | 162.95 | 31.2% |

Each value is the median of two complete jobs. The repeats were within 2%
for lead and within 7% for tin. This run does not separate the kernel's
contribution from that of spin pairing.

The baseline ran 9% (lead) and 14% (tin) faster here than in the 18 November
sweep, so the CPU timings from that sweep are not directly comparable.
Against those CPU timings (523.89 s for lead, 484.02 s for tin), the new
32³ GPU jobs would be about 3.2× and 3.5× faster, compared with about 2.0×
and 2.1× before the change. These cross-session ratios are indicative only.

## Validation

- **Kernel test.** [`derivative_kernels.cu`](../../tests/derivative_kernels.cu)
  compares every specialized and generic derivative path with a naive host
  DFT on 32³, 32×36×40, 40×32×36, 36×40×32, 24×32×24, 30×32×34, 24³, 36³
  and 40³ grids. It covers first and second derivatives, first-only,
  accumulating and in-place calls. The largest relative error was 9.1 × 10⁻¹⁴
  against a limit of 10⁻¹². Only the 32-point kernel supports accumulation
  along X; `hpsi` never requests it from the other paths.
- **Complete jobs.** All eight 1,000-step GPU endpoints match the archived
  CPU endpoints from the sweep, within 2.9 × 10⁻¹⁴ relative L2 for orbitals.
  The energy, quadrupole and monopole histories pass the standard
  observable tolerances. Gram error and particle drift are identical
  between builds. Tin and lead still fail the endpoint conservation limit
  on both builds, as they did on both backends in the sweep.
- **Graphs off.** For both nuclei, 100-step GPU runs with CUDA graphs on and
  off match a fresh CPU run within 3.3 × 10⁻¹⁵ relative L2.
- **Static.** Ten static oxygen-16 iterations on 32³, which now use the paired
  Hamiltonian, give densities within 1.7 × 10⁻¹⁶ of the CPU result.
- All 25 CUDA Python tests pass.

The [run record](summary.json) contains build hashes, timings and every
comparison. Raw wavefunctions and logs remain in the WSL cache.

## Reproduce

Build the unmodified source and this source in separate directories, then
run from the repository root. `--sweep` is the raw directory of the
200 fm/c sweep, which holds the 32³ checkpoints and CPU endpoints.

```bash
python3 CUDA/build.py --build-dir "$candidate" --arch sm_120
python3 CUDA/results/rtx5070-grid32/run.py "$run_dir" --sweep "$sweep_dir" \
  --baseline "$baseline" --candidate "$candidate" --report "${run_dir}.json"
nvcc -O3 -std=c++17 -arch=sm_120 CUDA/tests/derivative_kernels.cu -lcufft -o derivative_kernels
./derivative_kernels
```
