# Try WhatTheFFT in an existing project

The integrations are experimental, local and opt-in. A successful probe verifies a specific CPU code path at a pinned revision. It does not imply upstream adoption or predict a whole application's speed. No upstream repository is modified by installing WhatTheFFT.

| Project | Integration point | What the benchmark exercises |
|---|---|---|
| [SciPy](scipy) | Scoped Python backend | Signal processing, real batches, complex transforms |
| [PyTorch](pytorch) | Scoped Python mode | CPU inference, convolution, spectral filters |
| [FFmpeg](ffmpeg) | Two-file patch | AVTX checks and actual command-line audio filters |
| [GNU Radio](gnuradio) | Three-file patch | Single-precision gr-fft classes with one or eight inputs |
| [LAMMPS](lammps) | Four-file patch | PPPM simulation with one and two MPI ranks |
| [OpenCV](opencv) | External HAL package | Contiguous cv::dft calls in the core module |
| [JUCE](juce) | One-file patch | juce_dsp FFT versus FFTFallback on Linux |
| [FLINT](flint) | Caller-side header | Approximate double complex generic DFT only |
| [Audacity](audacity) | Two-file patch | RealFFTf, windowing and reordering |
| [Blender](blender) | Three-file patch | Ocean simulation with an isolated one-worker scheduler |

The [FFTW3 source adapter](../include/whatthefft/compat/fftw3.h) supports selected C++ call sites. Do not interpose it as a shared FFTW library, mix plans or allocators, or include both headers in one translation unit. FFTW wisdom, planner searches and multi-worker execution are outside the adapter.

## Build the library once

Run these examples in Bash from the repository root on x86-64 Linux. The probe scripts use Python 3.10 or newer and NumPy. For SciPy and PyTorch, install their packages and follow the linked examples. Each native host also needs its own build prerequisites.

```sh
prefix="$PWD/build/install"
dest="$PWD/build/hosts"
mkdir -p "$dest"
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib \
  -DBUILD_SHARED_LIBS=ON -DWTFFT_TESTS=ON -DWTFFT_TUNE_NATIVE=ON
cmake --build build/native --parallel 4
ctest --test-dir build/native --output-on-failure
cmake --install build/native --prefix "$prefix"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cp integrations/paths.example.json "$dest/paths.json"
python integrations/prepare.py
```

## Try one host

Use a clean local checkout at the revision in [targets.json](targets.json). This example builds both versions of FFmpeg. Substitute the lower-case host identifier and checkout path for another project. Check the project notes for prerequisites. The helper is local and does not contact GitHub. The upstream build itself may fetch dependencies.

```sh
host=ffmpeg
src=/path/to/FFmpeg
python integrations/prepare.py "$host" "$src" --check --pinned
python integrations/prepare.py "$host" "$src" --apply --pinned
git -C "$src" diff
bash integrations/build.sh "$host" "$src" "$dest/$host" "$prefix"
python integrations/validate.py --paths "$dest/paths.json" --only "$host" \
  --output "$dest/check-$host" --smoke
```

The patch leaves the host's default backend enabled. The build script sets the experimental option only in the opt build. For FLINT and OpenCV the patch step reports that no changes are needed. For Python, skip the native build and use `--only scipy torch` with the installed adapters. Use a fresh output folder per run.

To remove a patch from the checkout, run `python integrations/prepare.py "$host" "$src" --reverse`. The helper uses Git's patch checks and does not reset the working tree. Check the diff before reverting if you have made other edits.

## Validate all ten

After building the eight native targets and installing Python dependencies, run

```sh
run="$PWD/build/results"
mkdir -p "$run"
python benchmarks/holdout.py --seed 569506105 > "$run/holdout.csv"
taskset -c 3 python integrations/validate.py --paths "$dest/paths.json" \
  --holdout "$run/holdout.csv" --output "$run/hosts"
```

Select an available processor. The two-rank simulation uses the MPI launcher's placement. Set `TMPDIR` to a fast filesystem with several GB free for full output comparisons. Custom builds can use a separate paths file. Paths are relative to the file, with stock first and candidate second. The FLINT executable measures both paths in the same process.

The full run alternates measurement order. It checks the returned arrays, numerical errors and supported configurations before accepting results. A failed probe fails the suite after the other probes finish. Smoke runs only check setup. The [standalone benchmark](../benchmarks) tests the numerical kernels independently.

## Before proposing a change

- Read the upstream license and contribution guidelines. Review every line and test both feature states on the target platform. Include the exact build, the full timing distribution, slow cases, memory requirements and rollback instructions.
- Keep upstream decisions local to each project. For an external plugin, first evaluate whether documentation or a standalone example is sufficient.
- This work was prepared with OpenAI Codex. Follow the upstream human review and disclosure requirements, including those of [OpenCV](https://github.com/opencv/opencv/blob/5.x/AI_POLICY.md) and [Audacity](https://github.com/audacity/audacity/blob/master/AI_POLICY.md). No pull requests are opened by these tools.
- WhatTheFFT's own code is [0BSD](../LICENSE). Context lines in the patches retain their upstream licenses. Each host, optional dependency and linked executable remains subject to its own terms. Check the [JUCE terms](https://github.com/juce-framework/JUCE/blob/master/LICENSE.md) before building or distributing an application.
