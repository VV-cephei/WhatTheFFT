# OpenCV DFT HAL

Use host `opencv` in the [paired build](..). This external HAL package needs no OpenCV source changes. Supply these CMake arguments from the WhatTheFFT repository root when configuring the pinned OpenCV 5.x source.

```sh
-DOpenCV_HAL=WhatTheFFTHAL \
-DWhatTheFFTHAL_DIR="$PWD/integrations/opencv" \
-DCMAKE_PREFIX_PATH="$prefix"
```

Use a fresh build without these arguments for rollback. The probe builds the core module in Release mode for SSE3 with AVX2 dispatch, without IPP or OpenCL, and sets one OpenCV worker. It times `cv::dft` on rows and 2D arrays, including complex, full real-spectrum and packed CCS output and both precisions. It checks scaled inverses, in-place calls, partial rows and non-contiguous views. The adapter declines unsupported layouts and nonzero-row hints. Each thread caches its last forward and inverse plan and leases separate scratch to overlapping contexts.

This package assumes exclusive use of OpenCV's DFT HAL. At the [pinned revision](https://github.com/opencv/opencv/blob/16f4c7aef1524cb38dd9cfea8b82167116d648d0/modules/core/src/dxt.cpp#L3068) the 2D replacement's destructor calls the 1D release hook. The header guards against a competing 1D implementation before mapping that release hook. Review this detail again when changing OpenCV revisions.

Follow [OpenCV's AI policy](https://github.com/opencv/opencv/blob/5.x/AI_POLICY.md) before submitting any work. A human must review the code, take responsibility for it, explain its relevance and disclose generated material.
