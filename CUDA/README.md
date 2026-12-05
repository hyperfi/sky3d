# Single-GPU Sky3D backend

Start with the [GPU build guide](../docs/GPU_QUICKSTART.md), then run the
[oxygen-16 demo](../Test/GPU/README.md), which also compares the GPU result
with a CPU reference run.

This branch retains Sky3D's Fortran input and output and calls an FP64 CUDA
C++/cuFFT backend through a C ABI. The GPU computes Hamiltonians, Fourier
derivatives, predictor/corrector propagation, all five densities, Skyrme fields,
isolated or periodic Coulomb, and single-particle diagnostic reductions.
Densities and fields stay resident through dynamic steps, with explicit CPU
synchronization for output, external fields and center-of-mass corrections.

The static solver also uses GPU Hamiltonians, damped gradients, densities and
fields. Pairing, ordered Gram-Schmidt, basis overlaps, small LAPACK
diagonalizations, integrated energy output and file I/O retain the CPU paths.
M=0 geometry/multipoles use GPU reductions; other projections explicitly use
the native CPU diagnostic formulas. Static CPU-field fallback also retains
CPU moments, so they use the same relaxed density as the CPU solver.
These retained CPU components are part of
the measured complete jobs. Multi-GPU/MPI and out-of-core execution are deferred.

The CPU control fixes are described in [CPU_FIXES.md](../docs/CPU_FIXES.md).

## Measured results

These measurements were made on an Intel Core Ultra 7 265K with a GeForce
RTX 5070 (12 GB) under WSL2, with CUDA 13.0 and gfortran 13.3. The raw run
records are not part of this branch.

Each time below is one complete 200 fm/c job: 1,000 steps at 0.2 fm/c, 1 fm
spacing, fourth-order Taylor expansion, including startup, output every 50
steps and the final checkpoint. Both backends start from the same
CPU-prepared checkpoint. The CPU uses its fastest tested OpenMP thread count.

| Nucleus | Grid | CPU (s) | GPU (s) | CPU/GPU |
| --- | ---: | ---: | ---: | ---: |
| Oxygen-16 | 24³ | 38.16 | 9.27 | 4.12× |
| Oxygen-16 | 40³ | 308.17 | 49.11 | 6.28× |
| Tin-120 | 24³ | 119.59 | 72.98 | 1.64× |
| Tin-120 | 36³ | 916.46 | 230.99 | 3.97× |
| Tin-120 | 40³ | 1777.47 | 421.23 | 4.22× |
| Lead-208 | 24³ | 134.27 | 88.71 | 1.51× |
| Lead-208 | 36³ | 1125.25 | 287.28 | 3.92× |
| Lead-208 | 40³ | 2153.62 | 530.27 | 4.06× |

In every case, the GPU and CPU endpoint orbitals agreed within 1.1 × 10⁻¹³
relative L2, and the printed energy, quadrupole and monopole histories also
matched. The 32-point derivative kernel later reduced 32³ GPU job times by
31%, to 137.5 s for tin-120 and 163.0 s for lead-208. All the starting states
stopped at a 100-iteration static cap. Tin and lead also failed the 10⁻⁶
endpoint orthogonality and particle-number check on both backends, so these
timings measure throughput, not converged physics.

A 40³/0.6 fm 20Ne benchmark of 200 steps took 19.80 s on the GPU and 63.13 s
on the best parallel CPU setting (3.19×), as medians of three complete jobs.

Speed depends on the case and the hardware, and memory fit alone cannot
predict it. Benchmark the complete job against a parallel CPU run before
choosing the GPU for a new case.

## Build in WSL or Linux

The build requires a compatible NVIDIA GPU driver, CUDA toolkit with cuFFT,
g++/gfortran, make, FFTW3, LAPACK/OpenBLAS, and Python 3. The release
validators use Python 3.11+ and NumPy. See the
[GPU build guide](../docs/GPU_QUICKSTART.md#2-clone-and-compile) for toolkit
selection and build commands.

`CUDA_HOME` selects the toolkit root, such as `/usr` for Ubuntu's distro
toolkit or `/usr/local/cuda-12.2` for a versioned installation. When unset,
the builder checks `/usr/local/cuda/bin/nvcc` and then `PATH`. It links cuFFT
from the selected toolkit's library layout. Use `--host-compiler PATH` to
select nvcc's C++ host compiler for one build, for example
`--host-compiler /usr/bin/g++-10` for the CUDA 11.5 workaround.

The builder creates isolated `reference`, `cpu`, and `gpu` executables and
`libsky3d_gpu.so` under the ignored `CUDA/build/` directory. `Code/` objects and
production runs are untouched. The reference disables fast-math and FP
contraction. Both performance builds use `-O3 -march=native -ffast-math
-fopenmp` for their CPU code; CUDA uses complex128 without `--use_fast_math`.
`build.json` records flags, compiler versions, source and executable hashes.
Rebuild on each new machine because the CPU instructions and library paths
are host-specific. The default `--arch native` uses nvcc's GPU detection.
An explicit target such as `--arch sm_86` or `--arch sm_120` also works with
a toolkit supporting that target. The builder reports the selected compiler,
architecture and output directory. Build failures include a diagnostic and
the path to the full log.

The normal `Code/Makefile` and the 24Mg project Makefile still build CPU-only
executables without CUDA. Those executables reject `SKY3D_BACKEND=gpu`.

## Run and check VRAM

Use a fresh calculation directory containing `for005`, with fragment paths
resolved relative to that directory. The GPU backend requires `tfft=T`, even grid
dimensions, one process, and a complex128 Fortran build. It rejects MPI GPU
mode; this branch has no multi-GPU decomposition or out-of-core mode.

```bash
# From the repository, query a planned grid and ALL propagated orbitals:
python3 CUDA/preflight.py --grid 24 24 24 --states 20

# Or use a one-fragment for005 input and read nstmax from its checkpoint:
python3 CUDA/preflight.py --input /path/to/calculation/for005

# From the calculation directory:
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=close OMP_PLACES=cores
SKY3D_BACKEND=gpu /absolute/path/to/sky3d/CUDA/build/gpu/sky3d.gpu
# CPU comparison, with the same input, in another fresh directory:
SKY3D_BACKEND=cpu /absolute/path/to/sky3d/CUDA/build/cpu/sky3d.cpu
```

`SKY3D_BACKEND=cpu` also selects CPU execution in the GPU-linked executable.
Without this variable, the GPU-linked executable defaults to GPU in both dynamic
and static mode. Device 0 is used, respecting CUDA's device
visibility mapping. Set `CUDA_VISIBLE_DEVICES` before starting to select a GPU.

The preflight uses the backend's allocation formula and **actual cuFFT plan
workspace**, queried without allocating transform arrays. It includes the static preconditioner
plan and block reductions. It accounts for
all propagated states, including unoccupied orbitals; mass number alone is
not a sufficient memory estimate. For G grid cells and S states the arrays
require `G*(288*S + 1016) + 52*S + 16*(nx+ny+nz) + ceil(G/256)*max(10*S,38)*8` bytes,
plus cuFFT workspace. The per-axis Fourier factors account for the
`16*(nx+ny+nz)` term. The CUDA
context, plans, graph metadata and other applications also consume memory;
the safety reserve is therefore necessary. Host RAM is needed independently
for Sky3D's normal arrays and CPU work buffers.

The runtime independently checks currently free VRAM before array allocation.
It refuses cases above 80% of free memory and warns above 60%. Allocation can
still fail if another application consumes memory after the check. The optional
`SKY3D_GPU_MEMORY_FRACTION` permits values 0.05–0.95; the default 0.80 is
recommended. Use `--safety-fraction` to match an override in the CLI.
Exit codes are 0 for fit/pressure, 2 for insufficient memory, and 1 for an
unavailable/invalid preflight. A pressure result prints a warning.

```bash
# Simulate a tighter memory budget, while querying real cuFFT workspace:
python3 CUDA/preflight.py --grid 48 48 48 --states 208 --available-gib 6
```

Simulations are labeled and do not run the nucleus. Memory fit cannot predict
runtime. Oversubscription or extra chunk transfers in an alternative backend
may make it slower than parallel CPU; this backend refuses oversubscription.
Benchmark on the target machine before choosing GPU for a larger nucleus.

CUDA graphs replay each fixed propagation sequence, reducing repeated host
launches. Each Taylor order, timestep and alternating wavefunction pointer
has a separate cached graph. Field values are uploaded in place between
stages. `SKY3D_GPU_GRAPHS=0` disables replay for diagnosis or comparison.
The implementation uses one nonblocking stream and shared workspace, so FFTs
and buffer reuse remain ordered. See NVIDIA's [cuFFT graph support](https://docs.nvidia.com/cuda/cufft/index.html#cuda-graphs-support)
and [CUDA graphs guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html).

## Checking a build

The oxygen-16 demo compares a GPU run with a CPU reference run, and fails
unless the wavefunctions and printed observables agree. The unit tests cover
the VRAM preflight and every Fourier derivative path:

```bash
python3 -m unittest discover -s CUDA/tests -v
nvcc -O3 -std=c++17 -arch=native CUDA/tests/derivative_kernels.cu -lcufft -o /tmp/derivative_kernels
/tmp/derivative_kernels
```

## Component controls

All default to `1` in a GPU run. Use `0` for an explicit comparison path:

- `SKY3D_GPU_FIELDS`: CPU field construction; also disables device residency.
- `SKY3D_GPU_RESIDENT`: copy densities/fields at each stage.
- `SKY3D_GPU_DIAGNOSTICS`: native CPU moments and single-particle properties.
- `SKY3D_GPU_GRAPHS`: enqueue kernels/FFTs directly rather than replaying graphs.

These switches retain the same propagator and physical input. The standard
CPU executable requires no CUDA installation. `CUDA_VISIBLE_DEVICES` selects
the single GPU via NVIDIA's usual device visibility mapping.

## Moving to another machine

Copy the source, by cloning this branch or unpacking its zip archive, and
build on the new machine. Binaries, large states, `.tdd` files and compiler
products are intentionally excluded. From the top-level source directory:

```bash
export CUDA_HOME=/usr/local/cuda
python3 CUDA/build.py
python3 CUDA/preflight.py --grid 40 40 40 --states 20
```

Prepare each static nucleus locally or transfer the validated checkpoint
separately. Keep a matched parallel CPU control and benchmark the complete
job on that machine. A larger GPU or a case fitting in VRAM is not a speedup
prediction.
