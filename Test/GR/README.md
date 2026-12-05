# Oxygen-16 giant quadrupole resonance

This test computes the isoscalar giant quadrupole resonance of oxygen-16 with
the SV-bas force. An instantaneous Q20 boost is applied to the ground state
from `Test/Static`, which then evolves for 2,000 fm/c (10,000 steps of
0.2 fm/c) on a 24³ grid with 1 fm spacing. The strength function is computed
from the recorded quadrupole signal.

The same input runs on the CPU or the GPU. The executable and
`SKY3D_BACKEND` select the backend; the directory does not.

## Run

Build first with the [GPU build guide](../../docs/GPU_QUICKSTART.md). Then,
from the top-level source directory in Linux or WSL2 Bash:

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=close OMP_PLACES=cores
exe="$PWD/CUDA/build/gpu/sky3d.gpu"

# 1. Ground state: writes Test/Static/O16.
(cd Test/Static && cp for005.static for005 &&
 SKY3D_BACKEND=gpu "$exe" > static.log 2>&1)
grep 'Static convergence criterion met' Test/Static/static.log

# 2. Boost and 2,000 fm/c of evolution: reads ../Static/O16.
(cd Test/GR && cp for005.gr for005 &&
 SKY3D_BACKEND=gpu "$exe" > dynamic.log 2>&1)
tail -n 1 Test/GR/energies.res
```

For a CPU run, use `CUDA/build/cpu/sky3d.cpu` with `SKY3D_BACKEND=cpu`.

Measured on an RTX 5070 and an Intel Core Ultra 7 265K, both with eight
OpenMP threads (the fastest CPU setting for oxygen-16 on this grid):

| Run | CPU | GPU | CPU/GPU |
| --- | ---: | ---: | ---: |
| Static (369 iterations) | 8 s | 6 s | 1.3× |
| Dynamic (2,000 fm/c) | 393 s | 88 s | 4.5× |

The CPU and GPU printed histories agree within 1e-12. The last row of
`energies.res` starts with `2000.00   8.000   8.000`.

## Analyze

Use the [response analysis tool](../../Utils/Strength_Calculation/README.md).
Its `examples/test_gr_q20.toml` configuration reads this directory:

```bash
cd Utils/Strength_Calculation
python3 Fourier.py analyze --config examples/test_gr_q20.toml
```

The tool needs NumPy, Matplotlib and h5py; its README describes the setup.
Results go to `examples/test_gr_q20_output/`: `spectra.csv`, `summary.csv`,
`response.h5`, `metadata.json` and PDF/PNG plots.

The isoscalar Q20 strength has one dominant peak at 19.4 MeV, with a
centroid of 20.0 MeV over 5–35 MeV and an observed width of 2.7 MeV with
1 MeV exponential smoothing. Smaller structures appear near 15–16 MeV and
23–26 MeV. The configuration also analyzes the monopole signal induced by the
quadrupole boost. It is a signed cross response, several hundred times
weaker than the quadrupole peak and confined mainly below 5 MeV.

The total run is 2,000 fm/c, so the resolution limit `2 pi hbar / T` is
about 0.6 MeV. A shorter run broadens every feature in the spectrum.

`spectral_analysis.f90` is the original Fortran analysis. It reads
`extfield.res` and applies a cos⁴ window, but does not include the
normalization and sum-rule output of the Python tool.
