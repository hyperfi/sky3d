# Sky3D density cloud experiment

The volume views render the total neutron plus proton density in fm⁻³.
The static figure composites density along orthographic rays. The HTML
viewer rotates translucent isodensity layers and lets you raise the lower
density cutoff to inspect the interior. The meridional slices and axial
profiles give local density values, while the rendered volume also depends
on opacity and depth. The 3D views use equal spatial scales. HTML exports
include the plotting library and work offline.

![Static density clouds, axial density profiles and ⁸Be threshold sweep](results/static-density.png)

## Static Hartree–Fock results

Sky3D converged ⁸Be, ¹⁶O and ²⁰Ne with SLy5, Coulomb enabled, and pairing
disabled on a 40³ mesh with 0.6 fm spacing. The ⁸Be repeat used a 48³ mesh
with 0.5 fm spacing and the same 24 fm box. The densities were reconstructed
directly from the occupied spinors in the converged HF checkpoints. The
integrated densities recovered the expected particle numbers to better than
10⁻¹² in all four runs.

- **⁸Be** has two shallow axial maxima on both grids. At 0.6 fm spacing, the
  sampled peaks are 3.0 fm apart and the center is 6.0% below the peak. At
  0.5 fm spacing, the sampled peaks are 2.5 fm apart and the center is 6.4%
  below the peak. Both meshes show two connected regions at the tested
  cutoffs of 0.126, 0.128 and 0.130 fm⁻³. At 0.128 fm⁻³ the integral over
  each region is about 0.23 on the coarser mesh and 0.20 on the finer mesh.
  The bulk remains connected at lower cutoffs.
- **¹⁶O** is nearly spherical and has a connected bulk. At the near-peak
  cutoff of 0.150 fm⁻³, the compact density breaks into six small regions
  with equal integrals of about 0.13 on this Cartesian mesh. The component
  count is sensitive to which tail of the density distribution is selected.
- **²⁰Ne** is prolate with a connected core and a central axial density
  maximum in this SLy5 calculation. The cutoff sweep finds one connected
  region until the retained mass falls below the counting threshold.

The profiles pass through the density centroid along the eigenvector of the
largest second moment. The nearly spherical ¹⁶O case uses the mesh z axis.
The 3D overview aligns the longest principal axis vertically. The HTML views
retain the original Cartesian coordinates. The central slice contours are
spaced by 0.02 fm⁻³. The cutoff sweep identifies
face-connected regions on the native mesh at 0.002 fm⁻³ intervals and counts
regions whose integrated density is at least 0.1. [Numerical results](results/static-density.json)

⁸Be provides a known two-α benchmark, and ²⁰Ne is a documented candidate for
α clustering. The observed ⁸Be neck measures a modulation of the one-body
density. Identifying α correlations calls for additional evidence, such as
spin- and isospin-resolved nucleon localization or overlap with a
cluster-state wavefunction. [Skyrme HF cluster overlaps](https://doi.org/10.1103/PhysRevC.74.044311)
· [Nucleon localization in light nuclei](https://doi.org/10.1103/PhysRevC.83.034312)
· [EDF study of ²⁰Ne](https://doi.org/10.1038/nature11246)

## Reproduce the static study

From the repository root, build and run with Bash on Linux or WSL using the
standard Sky3D OpenMP build dependencies. Analysis uses Python 3.11 or newer.

```bash
bash projects/tdhf_density_cloud/run_experiment.sh
python -m pip install -r projects/tdhf_density_cloud/requirements.txt
python projects/tdhf_density_cloud/static_study.py
```

The runner creates a fresh `runs/static-study` directory. Pass a new directory
as its first argument for another run, and pass the same directory to
`static_study.py --runs`. The generator writes HTML and Sky3D-format density
snapshots to the experiment's `output/` directory, with the comparison
figure and measurements in `results/`.

## Plot an existing density snapshot

```bash
python projects/tdhf_density_cloud/cloud.py "path/to/frames/*.tdd" \
  --output density.html --title "Sky3D density"
```

The reader expects little-endian Sky3D `.tdd` files with four-byte Fortran
record markers and a `Rho` field. In Sky3D, set `mplot` to the output interval
and include `r` in `writeselect`. When given multiple snapshots, the viewer
orders them by Sky3D time and iteration and adds a playback slider. The axes,
color scale, and density-to-diameter mapping stay fixed across the series.
For a single snapshot, add repeatable `--extra-cutoff` options to create a
density-cutoff slider. Use `--half-width` and `--density-scale` with common
values to compare separate views.

The default renderer is `--render volume`. Use `--render points` to display
one marker per mesh site with diameter proportional to density.

## Oxygen-16 excitation pilot

The pilot probes the nearly spherical ¹⁶O state with isoscalar monopole
(IS0) and axial quadrupole (IS2) kicks. The comparison energies are the
observed 6.05 MeV \(0_2^+\) and 6.92 MeV \(2_1^+\) levels, which cluster
calculations associate with the ¹²C + α band. [Monopole benchmark](https://doi.org/10.1103/PhysRevC.85.034315)
· [Cluster-band calculation](https://doi.org/10.1103/PhysRevC.89.024302)
· [α-transfer measurements](https://www.sciencedirect.com/science/article/pii/S037594741830513X)

The dominant monopole and quadrupole responses occurred near 20.5 and
20.9 MeV, respectively. The signed maps show a radial breathing pattern
for IS0 and polar density changes opposite in sign to those at the
equator for IS2.

- **IS0.** The positive kick alone produced a local maximum at 5.22 MeV.
  Its strength dropped from 0.1074 to 0.00015 fm⁴/MeV after taking the
  opposite-kick half difference. Almost all of that feature was even
  under kick reversal. The odd strength near the 6.05 MeV benchmark
  was about 0.005% of the dominant peak in magnitude.
- **IS2.** A small maximum near 6.57 MeV was 0.18% of the dominant
  peak. At the 6.92 MeV benchmark the strength fell from 0.206 to
  0.109 fm⁴/MeV when the window was changed from cosine squared to
  cosine to the fourth power. This channel used a single kick amplitude.

The pilot provides no firm identification of either low-lying cluster
state. The finite time window and single grid limit mode assignments,
and weak-boost TDHF samples small-amplitude motion around one Slater
determinant. The maximum particle-number error was 6.5 × 10⁻⁸ or less,
and the maximum drift in the printed energy was below 7 × 10⁻⁶ MeV.
[Pilot figure](results/oxygen16-excitation.png) · [Numerical results](results/oxygen16-excitation.json)

The SLy5 HF reference was reconverged on a 32³ mesh at 0.75 fm spacing,
keeping the 24 fm box. Each trajectory used 4,000 steps at 0.2 fm/c and
saved the total density every 2 fm/c. The Taylor expansion used order 8.
The positive kicks were 0.002 fm⁻² in Sky3D's operator convention. IS0
was repeated at −0.002 fm⁻². Its odd response is half the difference of
the two kicked trajectories. IS2 uses the difference between the kicked
and unboosted trajectories. The zero-amplitude control uses the same
instantaneous-field path. Its normalized auxiliary external-field
diagnostic divides by the kick amplitude and is excluded from analysis.

The transform uses the imaginary part of the Fourier response with a
causal cosine-squared window. The 800 fm/c interval gives nominal
Rayleigh resolution of 1.55 MeV. The signed density fields use the same
normalization as the strength. Integrating a field against the kick
operator recovers the strength at the selected energy. Units are
fm⁻¹/MeV for the signed density response and fm⁴/MeV for the diagonal
strength. The density response shows where matter moves during a mode.
Its interpretation depends on the spectrum and on the single-determinant
TDHF approximation.

The commands below reproduce the GPU pilot on the RTX 5070 under WSL or
Linux. For a CPU run, pass the CPU executable for both arguments. The
runner creates a fresh directory. A third positional argument chooses
another run directory, which can be passed to `excitation.py --runs`.

```bash
python3 CUDA/build.py --build-dir projects/tdhf_density_cloud/runs/excitation-build --arch sm_120
bash projects/tdhf_density_cloud/run_excitation.sh \
  projects/tdhf_density_cloud/runs/excitation-build/cpu/sky3d.cpu \
  projects/tdhf_density_cloud/runs/excitation-build/gpu/sky3d.gpu
python projects/tdhf_density_cloud/excitation.py
```

## Static fragment overlap scan

This test compares the converged ¹⁶O Slater determinant with fixed,
self-consistent ¹²C + ⁴He fragment determinants. The fragment states were
converged with SLy5, Coulomb, and zero pairing on the same 40³ mesh and
0.6 fm spacing as ¹⁶O. Independent spherical and oblate oscillator seeds
were used for ¹²C. The ⁸Be checkpoint and two copies of the ⁴He reference
provide a comparison using the same overlap calculation.

| Target and template | Peak squared overlap | Separation at peak | Squared overlap at 4 fm |
| --- | ---: | ---: | ---: |
| ¹⁶O with ¹²C + α | 0.145 | 1.0 fm | 0.000605 |
| ⁸Be with α + α along its long axis | 0.785 | 2.7 fm | 0.578 |

Both ¹²C seeds converged to the same nearly spherical occupied subspace
within numerical precision. The ¹⁶O result is the same along all three
Cartesian directions at the precision quoted. The overlap peaks where the
two fragment centers are close and falls sharply at larger separations.
The ⁸Be benchmark retains a substantial two-fragment overlap at larger
separation and has negligible overlap for transverse displacements.
[Overlap figure](results/cluster-overlap.png)
· [Scan data](results/cluster-overlap.csv)
· [Checkpoint and validation details](results/cluster-overlap.json)

For each Cartesian direction, the centers are translated from −8 to 8 fm
in relative separation, in 0.1 fm increments. The individual shifts keep
the mass-weighted center fixed. We translate the occupied spinors using
Fourier phases and evaluate neutron and proton determinants independently.
For each species, the squared determinant of the target-to-fragment
overlap matrix is divided by the determinant of the fragment Gram matrix.
The product is the squared overlap with the normalized, antisymmetrized
template. The coincident ⁴He + ⁴He template has a singular Gram matrix and
is excluded. Direct Fourier shifts followed by real-space QR
orthonormalization cross-check the peak and 4 fm value in each direction.
[Published determinant overlap method](https://doi.org/10.1103/PhysRevC.74.044311)

The plotted densities of the templates are computed from their
orthonormalized spinors. The overlap curves compare a single intrinsic
determinant at each separation. Extracting a state-resolved cluster
overlap requires projection and a mixed many-body state with a specified
cluster channel. [Projected cluster calculation](https://doi.org/10.1103/PhysRevC.89.024302)

Prepare the ¹⁶O and ⁸Be checkpoints with the static study runner above,
then run the fragment preparation and scan. This run used the OpenMP CPU
executable for ⁴He and the CUDA executable for ¹²C. The preparation script
also accepts the CPU executable for both, by omitting its third argument.

```bash
bash projects/tdhf_density_cloud/run_overlap.sh \
  projects/tdhf_density_cloud/runs/static-study/build/sky3d.omp \
  projects/tdhf_density_cloud/runs/overlap-adaptive \
  projects/tdhf_density_cloud/runs/excitation-build/gpu/sky3d.gpu
python projects/tdhf_density_cloud/cluster_overlap.py
```
