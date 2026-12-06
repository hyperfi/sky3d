# Sky3D

## GPU backend: start here

Build Sky3D using the [GPU build guide](docs/GPU_QUICKSTART.md), then run the
**[oxygen-16 GPU demo](Test/GPU/README.md)**. The supplied inputs prepare a
ground-state checkpoint and use it for a short quadrupole TDHF run.

The backend uses GNU Fortran plus CUDA C++ with cuFFT and cuBLAS; NVIDIA Fortran
is not required.
Use Linux or WSL2 with a compatible NVIDIA GPU and toolkit. See the
[detailed GPU guide](CUDA/README.md) for options, VRAM checks and measured
timings, and [CPU_FIXES.md](docs/CPU_FIXES.md) for changes to the CPU path.

## About Sky3D

Sky3d is a nuclear time-dependent Hartree-Fock code.
It represents wave functions in a symmetry-unrestricted three-dimensional cartesian box, and operates in static and time-dependent modes.  The static mode is mainly for the generation of initial conditions for time-depdendent calcualtions, but the static version can be used in its own right to calculate ground states, or other states of interest via suitable constraints.

This is the v1.2 of the code which include an external boost of multipole type where the user can provide custom input that decides the nature of the multipole (monopole, quadrupole, octupole, and so on) boost. The principal aim is to calculate the multipole strength function, which is the Fourier transform of the time-dependent expectation value of the multipole operator, which has the same form as the external boost. The proper unit conversion is done so that we can extract the exact unit of the thus calculated strength function, which is comparable to the available literature in the field. The boundary conditions are chosen such that a Woods-Saxon-like function cuts off the external field, driving it to zero at the boundary.

To turn the `*.res` time signals of a dynamic run into strength functions, use
the [response analysis tool](Utils/Strength_Calculation/README.md) in
`Utils/Strength_Calculation`. It also reports sum-rule moments and, for E1,
photoabsorption cross sections and the dipole polarizability.


