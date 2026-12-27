# Audacity RealFFTf

Use host `audacity` in the [paired build](..). Install wxBase development headers and `wx-config`, or set `WX_CONFIG` to its executable. The [patch](opt-in.patch) adds `-DAU3_USE_WHATTHEFFT=ON` for the au3-fft target. Set it to OFF to restore the original implementation.

The helper compiles the upstream [RealFFTf.cpp](https://github.com/audacity/audacity/blob/f29cf3d9220dcf8fd053c54064fdd70976bc57d9/au3/libraries/au3-fft/RealFFTf.cpp) with and without the opt-in macro. It retains the existing FFTParam type, bit-reversed output and DC/Nyquist packing. Each thread caches the most recent size. Creating a plan on a cache miss can allocate. Unsupported cases and planning failures retain the original path.

The check compares raw packed data, reordered spectra and recovered time samples. Analysis includes windowing and frequency reordering. Synthesis includes packing, inverse and time reordering. These APIs use powers of two. Other PFFFT consumers, UI rendering, device I/O and whole exports are outside this comparison.

Before submitting, follow [Audacity's contribution policy](https://github.com/audacity/audacity/blob/master/AI_POLICY.md). Human review, the PR template disclosure and an Assisted-by trailer apply to substantial generated contributions.
