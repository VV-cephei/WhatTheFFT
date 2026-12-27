# LAMMPS PPPM

Use host `lammps` with the [paired build](..). Install MPI with `mpiexec`, FFTW3 development files and a CMake version supported by the pinned checkout. Select `-DFFT=WHATTHEFFT` with the WhatTheFFT prefix on `CMAKE_PREFIX_PATH`. Select `-DFFT=FFTW3` to switch back.

The [patch](opt-in.patch) keeps LAMMPS's [3D remaps and decomposition](https://github.com/lammps/lammps/blob/bb1f1322e69549e053da895e7c820f7c0a08a9a5/src/KSPACE/fft3d.cpp) and changes the CPU transforms under KSPACE. It identifies the chosen library in the log. The comparison uses double precision, KSPACE and MOLECULE enabled, one thread per rank, no OpenMP and FFTW threads disabled. Accelerators and distributed GPU libraries are outside this test.

The [fixture](in.pppm) integrates a perturbed neutral lattice of 1,000 charged atoms for 20 steps. [compare.py](compare.py) checks backend reporting, mesh dimensions and all sorted per-atom force components on every pair. It reports KSpace time and complete integration loop time, excluding process startup. One rank runs grids 32, 64 and 96. The additional grids are 45, 60 and 75. Two ranks repeat the middle grid from each set. MPI placement can affect small timing differences.
