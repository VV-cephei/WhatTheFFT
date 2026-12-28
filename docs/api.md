# Transform contract

## Direction and scale

For one axis of length *N*, output bin *k* is

$$Y_k = s \sum_{j=0}^{N-1} X_j \exp(\sigma\, 2\pi i j k / N).$$

The forward sign is −1 and the backward sign is +1. A multidimensional transform applies the same sign along every axis, and the total scale *s* once. Frequencies are in natural order. Let *P* be the product of the transformed lengths.

| Python normalization | Forward scale | Backward scale |
| --- | ---: | ---: |
| `None`, `"backward"` | 1 | 1/P |
| `"forward"` | 1/P | 1 |
| `"ortho"` | 1/√P | 1/√P |
| `"none"` | 1 | 1 |

In C and C++, specify the scale directly. The default C++ complex transform has forward sign and scale one. Single precision rounds the scale and twiddles to float.

## Memory and shapes

- Native plans accept 1 to 32 positive dimensions. Each axis has at most 2²⁴ points and the full transform has at most 2³¹−1 points, subject to available memory and platform address limits. The batch count is separate.
- Data is row-major. A complex value occupies two adjacent scalars, real component first. Use `WTFFT_F32` for float or `WTFFT_F64` for double, in all transform kinds.
- Native complex transforms use `WTFFT_C2C`. Real transforms use `WTFFT_R2C` for forward or `WTFFT_C2R` for inverse. Specify the **full real shape** in either direction. The spectrum replaces the last length *N* with ⌊N/2⌋+1 complex bins. C2R expects the Hermitian spectrum of a real signal.
- For data with Hermitian symmetry in the signal domain, use `WTFFT_H2R` (forward, −1) to take compact complex input to a full real spectrum and `WTFFT_R2H` (backward, +1) to reverse it. Supply the full shape. The same padding and batch rules apply to all four transforms with one real buffer.
- `wtfft_input_bytes` and `wtfft_output_bytes` give the packed sizes of one transform. Separate input and output must be disjoint and scalar-aligned. The ordinary batch API uses consecutive transforms and preserves separate input arrays.
- For streams of independent arrays, call `wtfft_many` once with the full batch. `wtfft_batch_width(plan)`, C++ `plan.batch_width()` and Python `plan.batch_width` report the preferred number of independent rows per SIMD group. Every batch size is supported. A final partial group runs through the ordinary transform. A width of one does not rule out SIMD within a row.
- Native in-place execution uses exactly the same pointer for both arrays. **Pad each real row** to 2(⌊N/2⌋+1) scalars. For instance, four 1024-point in-place real transforms occupy 4 × 1026 scalars. The padding is unspecified after inverse execution.
- Use `wtfft_destroy` to release a native plan. A plan owns mutable scratch. Create one per simultaneous native call. Execution allocates no memory. Plan construction may allocate several times the input size, particularly for Bluestein transforms and multidimensional real inverses.
- Creation failures return a null pointer and set errno. Execution returns zero on success and EINVAL on invalid pointers, misalignment or partial overlap. The caller owns the buffers and must provide their full capacity.

## Overlapping input frames and padded output

Use `wtfft_many_strided(plan, input, output, count, input_distance, output_distance)` in C or `plan.many_strided(input, output, count, input_distance, output_distance)` in C++. Both distances are **bytes between starts of whole transforms**. Samples inside a transform must still be contiguous. Distances must preserve scalar alignment and are ignored for zero or one frame.

A separate input can contain overlapping frames. A zero input distance reuses one frame. Output frames must be disjoint. The full spans of the two buffers, including gaps, must be disjoint unless both pointers and distances agree and there is space to run in place. Use the larger of the two packed sizes as the minimum frame distance for in-place transforms. The real-row padding rule above still applies.

For example, compute nine rectangular-window spectra with a hop of 256 samples. The input below holds 3,072 floats. The last frame starts at index 2,048.

```cpp
#include <whatthefft.hpp>
#include <complex>
#include <vector>

int main() {
    constexpr int frames = 9, n = 1024, hop = 256;
    constexpr int bins = n / 2 + 1;
    std::vector<float> signal(n + hop * (frames - 1));
    std::vector<std::complex<float>> output(frames * bins);
    whatthefft::Plan<float> forward(n, WTFFT_FORWARD, 1, WTFFT_R2C);
    forward.many_strided(signal.data(), output.data(), frames,
                         hop * sizeof(float), bins * sizeof(output[0]));
}
```

## Python

`Plan((h, w), real=True, dtype="float32")` accepts trailing dimensions `(h, w)` and produces `(h, w//2+1)`. Use `inverse=True` with the same full shape for the reverse direction. Preceding dimensions are batches. A plan casts inputs to the requested precision. For a two-dimensional array of one-dimensional frames, a contiguous last axis and a nonnegative row stride can use the native batch interface directly, including `numpy.lib.stride_tricks.sliding_window_view`. Other views may require a copy. Supply a separate contiguous output of the correct shape and dtype for reuse.

Use `Plan((h, w), hermitian=True)` to transform an input of shape `(h, w//2+1)` to a real `(h, w)` spectrum. Set `inverse=True` for the other direction. Use one of `real=True` and `hermitian=True` at a time. For example, 129 compact bins could represent either 256 or 257 samples. Both `irfft` and `hfft` infer 256, so pass `n=257` for the odd case.

```python
import numpy as np
import whatthefft as fft

spectrum = np.random.default_rng(4).normal(size=(3, 12, 257))
compact = fft.ihfftn(spectrum, axes=(1, 2))
assert compact.shape == (3, 12, 129)
restored = fft.hfftn(compact, s=(12, 257), axes=(1, 2))
np.testing.assert_allclose(restored, spectrum, atol=1e-12)
```

The named functions can move axes, crop and zero-pad. Use distinct axes. Integer input becomes double precision, float16 becomes float32, and float32/complex64 retain single precision. Complex input to a real forward transform raises TypeError. Calls release the GIL during native execution. The Python wrapper serializes access to one plan. Independent plans can execute concurrently.

Convenience functions cache up to eight plans of at most 2²⁰ points each. Call `clear_cache()` to release them. Larger transforms benefit from explicit plan reuse.

## Implementation

The portable kernel uses a Stockham mixed-radix transform with factors 2, 3, 4, 5, 7, 11 and 13. For a prime length, the planner can use Rader’s algorithm when the length minus one factors into supported radices. Bluestein convolution covers remaining lengths. A real transform at an odd length can use a shorter rectangular convolution between the full signal and its compact spectrum. Even real transforms can pack even and odd samples into a half-size complex transform and reconstruct mirrored pairs.

On x86-64, GCC and Clang can compile separate AVX2/FMA kernels. The CPU check runs in the baseline translation unit. Pass `-DWTFFT_AVX2=OFF` to exercise the portable path or `-DWTFFT_TUNE_NATIVE=ON` for local instruction scheduling.

The optimized planner uses packed vectors for powers of two and selected mixed lengths, including 48,000 samples. Interleaved kernels can decompose composite lengths and transform only the unsupported factor by convolution. For selected real and complex batches, a vector holds the same bin in four independent double-precision rows or eight single-precision rows. A row containing NaNs or a very loud signal therefore cannot contaminate its neighbors. Multidimensional transforms use adjacent columns in tiles.

Short smooth transforms use fixed schedules. Fused radix-6, radix-8 and radix-10 stages save intermediate reads and writes. Radices 6 and 10 use the Good–Thomas algorithm. For some prime factors the planner processes several independent Rader convolutions in parallel, including groups that fill only part of a vector.

Odd real transforms can split into a shorter real transform and several complex transforms. For batched real transforms, the grouped kernel starts with the largest supported odd factor and keeps only the independent bins between stages. The inverse traverses those stages in reverse and combines conjugate pairs directly for its final three- or five-point transform.

Large smooth transforms can split into column and row transforms with a tiled transpose. Large double-precision real power-of-two transforms combine mirrored rows before writing the compact output.

The implementation uses floating-point operations and rounds intermediate results. Runtime and theoretical circuit counts measure different properties.
