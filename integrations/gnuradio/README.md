# GNU Radio gr-fft

Use host `gnuradio` in the [paired build](..). The Linux recipe assumes GNU Radio's development dependencies including FFTW3f for the stock build, VOLK, Boost, shared fmt and spdlog built against external fmt. Enable `-DGR_FFT_WHATTHEFFT=ON` with the WhatTheFFT installation on `CMAKE_PREFIX_PATH`. Turn it off for the original FFTW path.

The [patch](opt-in.patch) redirects only the [gr-fft implementation](https://github.com/gnuradio/gnuradio/blob/ebfc0b06f4d3026565581c2e347ea56a1d6eea82/gr-fft/lib/fft.cc) to the source adapter. Applications keep the same class and buffer accessors. Each WhatTheFFT plan is single-threaded, including when the application requests more workers. Wisdom import, export and thread configuration are skipped on this path.

The probe uses the actual forward and reverse classes for real and complex float data. It checks the spectra, the unnormalized round trip and the batch offsets. Reported times are forward execution per transform for one or eight transforms per execution. The paired build isolates the two wisdom/cache directories. Radio I/O, device drivers and the flowgraph scheduler are outside the test.
