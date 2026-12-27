# Blender Ocean Modifier

Use host `blender` in the [paired build](..) with a C++20 compiler supporting the pinned Blender headers and FFTW3 development files. The isolated probe was compiled with GCC 15.2 on Linux. Use `CXX` to select a compiler.

The [patch](opt-in.patch) adds `-DWITH_OCEAN_WHATTHEFFT=ON` under `WITH_MOD_OCEANSIM`. Supply the WhatTheFFT prefix via `CMAKE_PREFIX_PATH`. Other Blender FFTW users still need FFTW. Disable the option for rollback. The shim is local to the ocean code.

The [probe](probe.cpp) includes upstream [ocean.cc](https://github.com/blender/blender/blob/322b32c6356a3eb85a78b3a3d7151f6478610f55/source/blender/blenkernel/intern/ocean.cc) directly. It calls BKE_ocean_simulate on seeded spectra, replacing scheduling primitives with a synchronous one-worker harness. It compares double-precision FFTW ESTIMATE against reused WhatTheFFT plans. Separate timings cover a single compact inverse, the height simulation and all eight fields. The input spectrum is restored outside the isolated inverse timer. The results exclude the GUI, viewport, mesh processing and multithreaded task scheduling. A full Blender build and scene validation are still needed for application-level claims.
