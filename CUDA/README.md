# Single-GPU Sky3D backend

Start with the [GPU build guide](../docs/GPU_QUICKSTART.md), then run the
[oxygen-16 demo](../Test/GPU/README.md). The recorded
[first-run check](results/20ne-40x40x40/single-gpu/onboarding-validation.json)
covers the native build, independent CPU/GPU preparation, 19 script tests,
and a manual 100-step TDHF run on the tested WSL host.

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
The historical [GPU audit](../docs/GPU_AUDIT.md) contains measurements of the
earlier source and standalone derivative probe; use the results here for this
integrated implementation.

## Current measured results

The [200 fm/c grid sweep](results/rtx5070-crossover-200/README.md) records
the RTX 5070 timings for oxygen-16, tin-120 and lead-208, with a comparison
against the RTX A2000 and Xeon workstation. A later
[32-point derivative kernel](results/rtx5070-grid32/README.md) cut 32³ job
times by 31% for tin-120 and lead-208.

The completed 40³/0.6 fm 20Ne benchmark takes **19.8037 s on GPU versus
63.1325 s on the best measured parallel CPU: 3.1879x faster**. These are
three-repetition medians of complete 200-step jobs, with identical output and
final checkpoint writing. CPU4, CPU8 and CPU20 were measured separately.
The independent coarse-grid 6000 fm/c response replay takes **499.0433 s
versus 1206.8849 s: 2.4184x** in one pair of full jobs. CPU, GPU and the saved
local quadrupole spectra agree across all three smoothing widths.
The archived coarse response nevertheless fails the physical orthogonality
gate on both CPU and GPU; matching its plot does not qualify it for production.
The [overlap study](../docs/ORTHOGONALITY_STUDY.md) tests the common numerical
failure directly. Reducing timestep or increasing Taylor order leaves the
coarse error floor unchanged; the settled 40³ state recovers the short-time
overlap invariant. Long response qualification remains separate.
See [SINGLE_GPU_RESULTS.md](../docs/SINGLE_GPU_RESULTS.md) for exact workloads,
validation evidence, orientation conventions and limits. Speed is case- and
hardware-dependent; memory fit alone cannot predict it.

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

## Reproduce final implementation checks

For the final implementation, use a validated checkpoint and an isolated build
directory. All numerical commands below run in WSL/Linux; substitute the
checkpoint path, GPU architecture and thread counts for the destination host.

```bash
python3 CUDA/build.py --arch native
python3 CUDA/benchmark.py --build-dir CUDA/build \
  --state /path/to/validated-20ne.tdhf --mode benchmark \
  --steps 200 --dt 0.1 --repetitions 3 --cpu-threads 4 8 20 --gpu-threads 8
python3 CUDA/validate_extended.py --build-dir CUDA/build \
  --state /path/to/validated-20ne.tdhf --output /path/to/extended.json
python3 CUDA/validate_single_gpu.py --build-dir CUDA/build \
  --state /path/to/validated-20ne.tdhf --mode controls --output /path/to/controls.json
python3 CUDA/validate_single_gpu.py --build-dir CUDA/build \
  --mode prepare --prepare-case 16o-sly5 \
  --prepare-mesh 40 --prepare-spacing 0.6 --maxiter 6000 --output /path/to/16o.json
python3 CUDA/validate_single_gpu.py --build-dir CUDA/build \
  --mode prepare --prepare-case 20ne-sly4-vdi --prepare-serr 1e-7 \
  --prepare-mesh 56 --prepare-spacing 0.42857142857142855 --dynamic-dt 0.05 \
  --maxiter 6000 --output /path/to/paired.json
python3 CUDA/validate_prepared_tdhf.py --build-dir CUDA/build \
  --preparation /path/to/paired.json --case 20ne-sly4-vdi \
  --output /path/to/paired-own-gpu.json
python3 CUDA/validate_memory.py --build-dir CUDA/build \
  --output /path/to/memory.json
```

The memory runner queries actual plans, checks pressure/refusal boundaries,
forces runtime refusal before device-bank allocation with an explicitly small
safety fraction, and runs a paired static calculation under CUDA memcheck.
It complements `benchmark.py --mode sanitizer`, which checks the dynamic path.
`audit_response_endpoint.py` audits a saved response comparison and exits 2
when its physical endpoint gates fail, preserving both backends' measurements
and the original limits in the JSON report.
The longer and independent-state runners preserve partial reports and raw
calculations if a convergence or comparison gate fails.
Static preparation needs no external checkpoint. Mesh and timestep choices
are explicit: the paired fixture required refinement and a smaller timestep
after strict CPU controls failed. The runner cannot relax its original static
stopping limit; it accepts an explicitly stricter criterion. See the result
report for the failed controls and the final validated settings.
`validate_prepared_tdhf.py` additionally evolves the GPU's own converged state
and compares physical fields and observables with the CPU workflow. For
`16o.json`, select `--case 16o-sly5`. Independently prepared orbitals can differ
by phase or by rotations within degenerate subspaces.

If a timestep fails after static validation, `resume_prepared_dynamics.py`
can reuse those states on the exact frozen build with an explicit new `--dt`.
It verifies the original stopping, fresh-field and checkpoint-hash gates first:

```bash
python3 CUDA/resume_prepared_dynamics.py --build-dir CUDA/build \
  --preparation /path/to/failed-paired.json --case 20ne-sly4-vdi \
  --dt 0.05 --output /path/to/paired-resumed.json
```

## Earlier milestones and reproducibility inputs

Large scientific data are excluded from Git. A fresh clone can generate a
20Ne state from the included SLy5 static input:

```bash
python3 CUDA/benchmark.py --prepare-state --static-serr 1e-4
```

The static calculation runs on CPU with the input's 3000-iteration limit.
The original 24³ static input did not reach its `serr=1e-6` criterion locally;
its measured fluctuation plateau was about `7.56e-5`. The command above
**explicitly** chooses `1e-4` for generating a performance benchmark state.
The production input remains unchanged, and the script never relaxes a
tolerance automatically. Omit the override to demand the original criterion,
or provide a separately validated checkpoint with `--state`.
State preparation is excluded from TDHF timings. The runner checks the
requested criterion and records it in `results/preparation.json`. A newly prepared
orientation can differ from the local z-aligned state used in saved results;
all CPU/GPU variants within one benchmark use the exact same state and hash.
These are implementation checks, not a claim of a new physical spectrum.

To reproduce with a local checkpoint:

```bash
python3 CUDA/benchmark.py \
  --state projects/icnpa2026_20Ne_Kresolved_E2/static/20ne_sly5_zaxis.tdhf
python3 CUDA/benchmark.py --state /path/to/20ne.tdhf --mode sanitizer
python3 CUDA/benchmark.py --state /path/to/20ne.tdhf --mode restart
python3 CUDA/check_preflight.py
python3 CUDA/check_static.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s CUDA/tests -v
```

The default validation runs 100 steps for 24³ and rectangular 28×26×24 grids,
and for `mrescm=1`. It compares the final complex wavefunctions, neutron/proton
rho/tau/current/spin/spin-orbit densities, potentials, printed energies and
moments against a one-thread strict CPU reference. It also compares initial
Hamiltonian and densities directly. Near-zero vector fields use absolute
tolerances. Tolerances and measured errors are in `results/validation.json`.
The near-zero collective-flow diagnostic (`j²/rho`) is sensitive to roundoff
in rectangular padding: CPU fast-math versus strict CPU alone differed by
about `1.4e-6 MeV` at time zero. Its absolute comparison tolerance is `5e-6 MeV`;
total/integrated/kinetic energies and moments retain the tighter tolerance.
The sanitizer checks an integrated two-step GPU run separately from timings.
The restart check resumes the same strict CPU checkpoint from step 20 to 40
on all three executables and compares final wavefunctions, fields and output.

The default benchmark uses 500 steps (`dt=0.2 fm/c`, 100 fm/c), three complete
jobs per configuration, CPU thread counts 4/8/20 and GPU CPU-side threads 8.
Jobs run sequentially with rotated/reversed ordering and separate warmups.
Startup, initial/final checkpoints and `mprint=10` diagnostic work are included;
`mplot=0` is identical for all timing jobs. The runner checks finite outputs,
particle numbers and all final GPU wavefunctions/printed trajectories against
the best measured CPU configuration. Validation overhead and sanitizer are
excluded. Adjust `--cpu-threads` and `--gpu-threads` for another machine.

Raw inputs, logs, checkpoints and density files stay in a fresh directory
under `~/.cache/sky3d-benchmark-*`. Only small JSON summaries are versioned.
`results/benchmark-launches.json` preserves the pre-graph integrated benchmark;
`results/benchmark.json` contains the earlier coarse CUDA-graph milestone.
Current repaired-build timings are in
`results/20ne-40x40x40/single-gpu/benchmark-final4.json`.

The local result and numerical limits are summarized in
[GPU_PILOT_RESULTS.md](../docs/GPU_PILOT_RESULTS.md). Larger nuclei, long physical
trajectories, other forces/pairing options, longer restart histories and different
machines need their own comparisons before production use.

The follow-up [static convergence study](../docs/STATIC_CONVERGENCE.md)
explains the coarse-grid plateau and provides a settled 40³/0.6 fm CPU state
meeting the original `1e-6` threshold in fresh fields. Reproduce it with
`static_convergence.py`; its diagnostic builds and raw output stay in WSL's
cache. This finer checkpoint has separate GPU validation and matched timing;
`benchmark.py` now reads grid dimensions and spacing from the checkpoint.
For a non-24³ grid, results default to a separate directory such as
`results/20ne-40x40x40/`, preserving the earlier 24³ evidence.

The 40³ mesh requires a smaller tested timestep: `dt=0.2` became unstable
even on the strict CPU reference. The finer-grid comparisons use an explicit
`dt=0.1`, with Taylor order 4. The time-zero near-vacuum flow diagnostic also
needs an explicit `1e-5 MeV` tolerance: CPU fast-math versus strict CPU differed
by `7.9e-6 MeV` in rectangular padding. Later flow values retain `5e-6 MeV`,
and wavefunctions, fields and total energies keep their existing tolerances.

```bash
python3 CUDA/benchmark.py --state /path/to/fine_20ne.tdhf \
  --dt 0.1 --initial-flow-atol 1e-5 --mode validate
python3 CUDA/benchmark.py --state /path/to/fine_20ne.tdhf \
  --dt 0.1 --initial-flow-atol 1e-5 --mode benchmark \
  --steps 200 --repetitions 3
python3 CUDA/benchmark.py --state /path/to/fine_20ne.tdhf \
  --dt 0.1 --initial-flow-atol 1e-5 --mode sanitizer
python3 CUDA/benchmark.py --state /path/to/fine_20ne.tdhf \
  --dt 0.1 --initial-flow-atol 1e-5 --mode restart
python3 CUDA/profile_stages.py --state /path/to/fine_20ne.tdhf \
  --dt 0.1 --steps 100 \
  --validation CUDA/results/20ne-40x40x40/validation.json \
  --output CUDA/results/20ne-40x40x40/profile.json
```

The stage profiler builds instrumented copies in WSL's cache, verifies their
wavefunctions and observables against passed uninstrumented validation jobs,
and times the serialized coordinator around OpenMP/CUDA work. Its GPU stage
times include synchronization and density download; field stages include
upload. Nested Skyrme, Coulomb and diagnostic timings must not be added to
the non-overlapping stage totals. Use separate uninstrumented jobs for speedup.

The [fine-grid checkpoint report](../docs/FINE_GRID_GPU_RESULTS.md) records
passed validation, memory checking and restart comparisons, followed by three
200-step timing repetitions. The local medians are 62.60 seconds for the best
CPU configuration and 43.45 seconds for GPU (1.441×, 30.6% less wall time).
CPU field construction and diagnostics account for about half the instrumented
GPU job and are the next measured optimization targets.

The [single-GPU plan](../docs/SINGLE_GPU_PLAN.md) sets the order and numerical
gates for further work; multi-GPU is deferred. Its first validation block uses
the settled Sly5 20Ne state, runs 10 fm/c boosted/unboosted controls against
strict CPU, exercises dt=0.1/0.05 and Taylor orders 4/6, and extends the matched
parallel CPU/GPU trajectory to 100 fm/c:

```bash
OPENBLAS_NUM_THREADS=1 python3 CUDA/validate_extended.py \
  --state /path/to/fine_20ne.tdhf --initial-flow-atol 1e-5 \
  --output CUDA/results/20ne-40x40x40/extended-validation.json
```

The runner verifies source/executable/library hashes against the build
manifest. It checks endpoint, particle count, occupied-state overlaps and
fixed-setting CPU/GPU equivalence, with raw output in a fresh WSL cache
directory. The longer run compares optimized parallel CPU with GPU; strict CPU
comparisons are the short controls. Timestep/order sensitivity and integrated
energy drift are recorded separately, without assigning them a production
accuracy pass. The JSON preserves partial evidence on a failure. This block
does not complete the wider validation matrix or establish a response spectrum.

Audit the direct Coulomb term's diagnostic time level after that report passes:

```bash
OPENBLAS_NUM_THREADS=1 python3 CUDA/check_energy_timing.py \
  --validation CUDA/results/20ne-40x40x40/extended-validation.json \
  --output CUDA/results/20ne-40x40x40/energy-timing.json
```

At the first validation milestone, `tinfo` preceded the final `skyrme` field refresh. The audit
recomputes isolated Coulomb from each saved endpoint density using the existing
solver's kernel, verifies its time-zero potential against Sky3D, and measures
the direct Coulomb energy correction. It changes no evolution or output files.
Printed energies are rounded to `1e-7 MeV`; this check does not assign a physical
convergence pass or correct the single-particle diagnostic energy.

The [first validation milestone](../docs/EXTENDED_GPU_VALIDATION.md) records
17 passed numerical jobs and the measured diagnostic timing issue.

The subsequent [energy correction and response report](../docs/ENERGY_FIX_AND_QUADRUPOLE.md)
records the fix: endpoint fields are refreshed before diagnostics, while
external-pulse propagation timing is preserved. Kick/pulse trajectories,
diagnostic intervals and two restart boundaries pass the new regression
checks. Fresh matched 40³ timings are 61.79 seconds for CPU and 42.61 seconds
for GPU: 1.450× speedup, or 31.04% less wall time, for 200 steps at dt=0.1.
Those timings describe the earlier hybrid implementation. Fields, diagnostics
and static acceleration have since been implemented; use the final report for
current measurements.

The response replay uses the original local z-aligned 24³ state and archived
6000 fm/c K=0 data, which are excluded from Git. It compares both backends
with the saved time signal and all three smoothing widths without fitting or
shifting the curves:

```bash
OPENBLAS_NUM_THREADS=1 python3 CUDA/compare_quadrupole.py \
  --build-dir /path/to/current/build --particle-atol 5e-6 \
  --output CUDA/results/20ne-k0-response
```

The local full replay passed: spectrum relative L2 differences are below
8.4e-13 against current CPU and 1.3e-12 against the saved calculation for all
three widths. All three Gamma_sm=0.5 MeV curves give the giant-quadrupole peak
at 16.55 MeV. The long coarse-grid pair took 19.46 minutes on CPU and 17.84
minutes on GPU (1.091×); this one matched pair is separate from the repeated
fine-grid benchmark. Plots and a small JSON are in `results/20ne-k0-response`.

The explicit replay particle budget reflects the measured 3.26e-6 neutron
drift already present in the archived coarse-grid calculation. Other checks
retain their default 1e-6 limit. Reproducing that saved case does not establish
fine-grid convergence, K=1/2 agreement or agreement with experimental data.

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

Clone the `gpu` branch and build locally; binaries, large
states, `.tdd` files and compiler products are intentionally excluded:

```bash
git clone --branch gpu --single-branch https://github.com/hyperfi/sky3d.git
cd sky3d
export CUDA_HOME=/usr/local/cuda
python3 CUDA/build.py
python3 CUDA/preflight.py --grid 40 40 40 --states 20
```

Prepare each static nucleus locally or transfer the validated checkpoint
separately. Keep a matched parallel CPU control and benchmark the complete
job on that machine. A larger GPU or a case fitting in VRAM is not a speedup
prediction. See [the final single-GPU report](../docs/SINGLE_GPU_RESULTS.md)
for measured workloads, numerical coverage and scientific limits.
