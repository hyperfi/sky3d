# Single-GPU Sky3D backend

Start with the [GPU build guide](../docs/GPU_QUICKSTART.md), then run the
[oxygen-16 demo](../Test/GPU/README.md), which also compares the GPU result
with a CPU reference run.

This branch retains Sky3D's Fortran input and output and calls an FP64 CUDA
C++ backend, using cuFFT and cuBLAS, through a C ABI. The GPU computes
Hamiltonians, Fourier derivatives, predictor/corrector propagation, all five
densities, Skyrme fields, isolated or periodic Coulomb, and single-particle
diagnostic reductions.
Densities and fields stay resident through dynamic steps, with explicit CPU
synchronization for output, external fields and center-of-mass corrections.

The static solver keeps the orbitals on the GPU through its iterations. The
GPU computes Hamiltonians, damped gradients, densities and fields, and uses
cuBLAS for the Hamiltonian matrix, the orbital rotation after each
diagonalization, and Gram-Schmidt orthonormalization. Gram-Schmidt runs as a
Cholesky QR, which in exact arithmetic gives the same orthonormal orbitals as
the CPU loop in state order. The small LAPACK eigenvalue problems and
Cholesky factors, pairing, integrated energy output and file I/O retain the
CPU paths. The orbitals are copied to the host for pairing, checkpoints and
CPU diagnostics. M=0 geometry/multipoles use GPU reductions; other
projections explicitly use the native CPU diagnostic formulas. Static
CPU-field fallback also retains CPU moments, so they use the same relaxed
density as the CPU solver. These retained CPU components are part of the
measured complete jobs. Multi-GPU/MPI and out-of-core execution are deferred.

The CPU control fixes are described in [CPU_FIXES.md](../docs/CPU_FIXES.md).

## Measured results

These measurements were made on an Intel Core Ultra 7 265K with a GeForce
RTX 5070 (12 GB) under WSL2, with CUDA 13.0 and gfortran 13.3. The raw run
records are not part of this branch.

Each time below is one complete 200 fm/c job: 1,000 steps at 0.2 fm/c, 1 fm
spacing, fourth-order Taylor expansion, including startup, output every 50
steps and the final checkpoint. Both backends start from the same
CPU-prepared checkpoint. The CPU uses its fastest tested OpenMP thread count.

| Nucleus | Grid | CPU (s) | GPU 0.0.1 (s) | GPU now (s) | Gain | CPU/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oxygen-16 | 24³ | 38.16 | 9.27 | 6.54 | 1.42× | 5.83× |
| Oxygen-16 | 32³ | 121.28 | 18.25 | 14.17 | 1.29× | 8.56× |
| Oxygen-16 | 36³ | 188.59 | 27.92 | 22.36 | 1.25× | 8.43× |
| Oxygen-16 | 40³ | 308.17 | 49.11 | 33.58 | 1.46× | 9.18× |
| Tin-120 | 24³ | 119.59 | 72.98 | 45.69 | 1.60× | 2.62× |
| Tin-120 | 32³ | 484.02 | 137.46 | 120.86 | 1.14× | 4.00× |
| Tin-120 | 36³ | 916.46 | 230.99 | 172.03 | 1.34× | 5.33× |
| Tin-120 | 40³ | 1777.47 | 421.23 | 267.27 | 1.58× | 6.65× |
| Lead-208 | 24³ | 134.27 | 88.71 | 55.95 | 1.59× | 2.40× |
| Lead-208 | 32³ | 523.89 | 162.95 | 146.21 | 1.11× | 3.58× |
| Lead-208 | 36³ | 1125.25 | 287.28 | 209.96 | 1.37× | 5.36× |
| Lead-208 | 40³ | 2153.62 | 530.27 | 323.82 | 1.64× | 6.65× |

"GPU 0.0.1" is the tagged `sky3d-gpu-0.0.1` build; a recheck of tin-120 24³
on that build took 71.6 s. "GPU now" adds two changes found by profiling. On
this GPU, FP64 runs at 1/64 of the FP32 rate, and the derivative kernels
were limited by FP64 instruction throughput, not memory. The in-warp FFT
butterflies now use a per-lane ±1 sign in one FMA, rather than computing both
branches of each butterfly, which cut FP64 instructions in the 24- and
40-point kernels by about 40%. The Hamiltonian kernels also read per-cell
field coefficients that are computed once whenever the fields change. That
helps the 24³ path by 3–6%; on 32³ to 40³, those kernels are memory-bound and
it has no measurable effect.

In every case, the GPU and CPU endpoint orbitals agreed within 1.1 × 10⁻¹³
relative L2, and the printed energy, quadrupole and monopole histories also
matched. Each time is a single job. All the starting states
stopped at a 100-iteration static cap. Tin and lead also failed the 10⁻⁶
endpoint orthogonality and particle-number check on both backends, so these
timings measure throughput, not converged physics.

A 40³/0.6 fm 20Ne benchmark of 200 steps took 19.80 s on the GPU and 63.13 s
on the best parallel CPU setting (3.19×), as medians of three complete jobs.
That measurement predates the two changes above.

### Static iterations

Each time below is one complete static job of 100 iterations from the
harmonic-oscillator start, the same cap used to prepare the starting states
above, including startup and the final checkpoint. Diagonalization runs from
iteration 21. Tin uses VDI pairing; oxygen and lead have none. The thread
settings are those of the dynamic table.

| Nucleus | Grid | States | CPU (s) | GPU before (s) | GPU now (s) | Gain | CPU/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oxygen-16 | 40³ | 16 | 14.52 | 7.61 | 5.61 | 1.36× | 2.59× |
| Tin-120 | 24³ | 170 | 37.31 | 38.43 | 11.94 | 3.22× | 3.12× |
| Lead-208 | 24³ | 208 | 53.76 | 56.89 | 9.38 | 6.07× | 5.73× |
| Tin-120 | 40³ | 170 | 242.53 | 209.27 | 46.50 | 4.50× | 5.22× |
| Lead-208 | 40³ | 208 | 351.50 | 311.46 | 44.64 | 6.98× | 7.87× |

"GPU before" ran the Hamiltonian matrix overlaps, the orbital rotation after
each diagonalization and Gram-Schmidt as CPU loops over pairs of states,
copying the orbitals between host and device several times per iteration.
These took about 85% of the GPU job for tin-120 on 40³. "GPU now" keeps the
orbitals on the device and runs these steps as cuBLAS matrix products. Tin's
pairing still reads the orbitals on the host, which costs one device-to-host
copy per iteration.

The GPU and CPU results agreed in every case: single-particle energies within
2 × 10⁻¹² MeV, printed convergence histories exactly (apart from the γ angle
of spherical oxygen-16), and occupation-weighted density matrices within
5 × 10⁻⁸ relative. Individual orbitals within a degenerate level are not
unique, and the earlier GPU build and the CPU already differ in that choice.
The GPU orbitals were orthonormal within 6 × 10⁻¹⁴. Oxygen-16 in `Test/Static`
still converges at iteration 369 with the same energy.

### Grid sizes

Each Fourier derivative along a grid line runs as one fused kernel: it reads
the line, transforms it, scales the modes and transforms back in registers and
warp shuffles, then writes the first and second derivatives. The 24-, 32-, 36-
and 40-point kernels are written by hand. A templated kernel covers other
lengths: it splits an n-point line over 2, 4 or 8 lanes holding at most 16
points each, and builds the register transform from 2-, 3-, 5-, 7-, 11- and
13-point pieces at compile time. When the lane and register counts are
coprime it needs no twiddles between them; otherwise it applies them as the
32-point kernel does. The build instantiates it for 16, 18, 20, 22, 26, 28,
30, 44, 48, 52, 56, 60 and 64; `python3 CUDA/build.py --extra-fused-sizes
72,80` adds even lengths up to 128. Any other even length uses cuFFT, with
separate passes to reorder, scale and transform the data. The preflight names
the lengths of a planned grid that will use cuFFT.

Each row below is tin-120, 170 states, from a 10-iteration static state on
that grid. The cost per step is the difference between 300-step and 100-step
jobs, divided by 200, so startup cancels.

| Grid | Derivative path | cuFFT (ms/step) | Fused (ms/step) | Gain | ns per cell and state |
| --- | --- | ---: | ---: | ---: | ---: |
| 24³ | 8 lanes × 3 (hand) | | 56.3 | | 23.9 |
| 28³ | 4 lanes × 7 | 195.9 | 87.7 | 2.24× | 23.5 |
| 32³ | 4 lanes × 8 (hand) | | 123.4 | | 22.2 |
| 36³ | 4 lanes × 9 (hand) | | 185.3 | | 23.4 |
| 40³ | 8 lanes × 5 (hand) | | 256.7 | | 23.6 |
| 44³ | 4 lanes × 11 | 1205.0 | 377.0 | 3.20× | 26.0 |
| 48³ | 4 lanes × 12 | 884.3 | 493.1 | 1.79× | 26.2 |

The cuFFT fallback was slowest on 44³, whose length has the factor 11. With
the fused kernels, the wavefunctions after 300 steps matched the cuFFT runs
within 3 × 10⁻¹⁵ relative L2. These grids also use the Hamiltonian kernel
that updates both spin components of a grid point together, which was
previously limited to 32³, 36³ and 40³; it gave the last 7–11% of the gains
above.

Speed depends on the case and the hardware, and memory fit alone cannot
predict it. Benchmark the complete job against a parallel CPU run before
choosing the GPU for a new case.

## Build in WSL or Linux

The build requires a compatible NVIDIA GPU driver, CUDA toolkit with cuFFT and cuBLAS,
g++/gfortran, make, FFTW3, LAPACK/OpenBLAS, and Python 3. The release
validators use Python 3.11+ and NumPy. See the
[GPU build guide](../docs/GPU_QUICKSTART.md#2-clone-and-compile) for toolkit
selection and build commands.

`CUDA_HOME` selects the toolkit root, such as `/usr` for Ubuntu's distro
toolkit or `/usr/local/cuda-12.2` for a versioned installation. When unset,
the builder checks `/usr/local/cuda/bin/nvcc` and then `PATH`. It links cuFFT
and cuBLAS from the selected toolkit's library layout. Use `--host-compiler PATH` to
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
require `G*(288*S + 1304) + 52*S + 32*S^2 + 16*(nx+ny+nz) + ceil(G/256)*max(10*S,38)*8`
bytes, plus cuFFT workspace. The `32*S^2` term holds the static solver's two
state-by-state matrices; cuBLAS also allocates a small workspace of its own.
The per-axis Fourier factors account for the `16*(nx+ny+nz)` term. The CUDA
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
nvcc -O3 -std=c++17 -arch=native CUDA/tests/derivative_kernels.cu -lcufft -lcublas -o /tmp/derivative_kernels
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
