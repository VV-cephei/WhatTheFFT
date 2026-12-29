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

Fourier and real-to-real convenience functions each cache up to eight plans of at most 2²⁰ points. The short path for repeated trailing axes keeps up to eight more plans and layout descriptions. The PyTorch CPU adapter shares a pool of four plans across modes. Caches retain no user arrays. Larger transforms benefit from explicit plan reuse. `clear_cache()` drops the cache references, including those for Hankel coefficients. Live PyTorch modes retain their current pool until released.

`fftfreq`, `rfftfreq`, `fftshift` and `ifftshift` use NumPy’s helpers. For lengths from 0 to 2²⁴, `next_fast_len(n)` and `prev_fast_len(n)` return nearby lengths with factors 2, 3, 5, 7 and 11. Use `real=True` to restrict these to 2, 3 and 5. These are padding hints. An exact-length FFT can be faster, and padding changes the frequency grid.

## Cosine and sine transforms

| Basis | 1D forward and inverse | N-dimensional forward and inverse |
| --- | --- | --- |
| Discrete cosine | `dct`, `idct` | `dctn`, `idctn` |
| Discrete sine | `dst`, `idst` | `dstn`, `idstn` |

Pass the same `type` from 1 to 4 in both directions. The default is 2. The inverse of type II uses the type III kernel and vice versa. The Python functions accept `n` and `axis` or `s` and `axes`, plus `norm`, `orthogonalize` and `out`. Complex input transforms the real and imaginary parts separately. `R2RPlan` accepts a single length or a tuple of trailing dimensions for real arrays and supports the same reuse and closure rules as `Plan`.

```python
import numpy as np
import whatthefft as fft

tiles = np.random.default_rng(7).normal(size=(4, 8, 8))
coeff = fft.dctn(tiles, type=2, axes=(-2, -1), norm="ortho")
recovered = fft.idctn(coeff, type=2, axes=(-2, -1), norm="ortho")
np.testing.assert_allclose(recovered, tiles, atol=1e-12)

with fft.R2RPlan(8, "dst", type=4) as sine:
    rows = sine(tiles)
np.testing.assert_allclose(fft.idst(rows, type=4), tiles, atol=1e-12)
```

For one real axis of length *N*, the unscaled pair multiplies by *L*. Use *L* in place of *P* in the normalization table for each axis.

| Basis | L | Restrictions |
| --- | ---: | --- |
| DCT-I | 2(N−1) | N ≥ 2, L ≤ 2²⁴ |
| DST-I | 2(N+1) | L ≤ 2²⁴ |
| DCT/DST-II, III and IV | 2N | N ≤ 2²⁴ |

By default `norm="ortho"` also enables endpoint weights. Set `orthogonalize` explicitly to control them independently of the overall scale. Type I cosine weights both endpoints. Type II cosine divides the first output by √2, type II sine divides the last output by √2, and type III multiplies the corresponding input by √2.

For C use `wtfft_create_r2r(n, WTFFT_DCT_II, WTFFT_F64, WTFFT_FORWARD, 1.0, 0)`. For C++ use `whatthefft::Plan<double> forward(n, WTFFT_DCT_II)`. The other bases are `WTFFT_DCT_I` through `WTFFT_DCT_IV` and `WTFFT_DST_I` through `WTFFT_DST_IV`. Use `WTFFT_BACKWARD` and scale 1/L to invert a scale-one forward plan. For more than one axis, pass one basis per dimension to `wtfft_create_r2r_nd`. The C++ constructor takes the same shape and basis arrays. Both buffers hold a real scalar per point, including in-place execution. The regular batched and strided calls work unchanged.

```cpp
const int shape[] = {32, 45};
const wtfft_basis bases[] = {WTFFT_DCT_II, WTFFT_DST_I};
whatthefft::Plan<double> forward(2, shape, bases);
whatthefft::Plan<double> inverse(2, shape, bases, WTFFT_BACKWARD,
                                 1.0 / (64 * 92));
```

The two-dimensional example uses the cosine basis down columns and the sine basis across rows. The inverse scale divides by the product of the periods for all axes. Python `R2RPlan((32, 45), "dct", type=2)` uses one basis for both axes and applies the selected normalization automatically.

## Logarithmic Hankel transforms

Install the SciPy extra to use `fht`, `ifht` and `fhtoffset`. The last axis is a real grid spaced by `dln` in log radius. SciPy supplies special functions for the Bessel coefficients. WhatTheFFT performs the forward real and inverse real FFTs. Up to eight coefficient arrays for lengths at most 2²⁰ are cached. Nonzero bias applies double-precision exponential weights.

```python
import numpy as np
import whatthefft as fft

a = np.exp(-np.linspace(-4, 4, 257)**2)
offset = fft.fhtoffset(0.03125, mu=0.5)
b = fft.fht(a, 0.03125, mu=0.5, offset=offset)
np.testing.assert_allclose(fft.ifht(b, 0.03125, mu=0.5, offset=offset), a, atol=1e-12)
```

An unsuitable bias may make the DC coefficient singular. A warning identifies such cases, and the missing coefficient cannot be recovered. On an even grid, `fhtoffset` helps avoid a small real Nyquist coefficient.

## Implementation

The scalar kernel uses a Stockham mixed-radix transform with factors 2, 3, 4, 5, 7, 11 and 13. For a prime length, the planner can use Rader’s algorithm when the length minus one factors into supported radices. Bluestein convolution covers remaining lengths. A real transform at an odd length can use a shorter rectangular convolution between the full signal and its compact spectrum. Even real transforms can pack even and odd samples into a half-size complex transform and reconstruct mirrored pairs.

For compatible GCC and Clang targets, the portable planner packs two doubles or four floats into 128-bit vectors. It uses separate real and imaginary vectors within each Stockham stage. Adjacent packets can overlap at the end of an odd-length group, so callers need no padding. At suitable odd real lengths, the first digit keeps only the independent bins and the inverse visits the same stages in reverse order. Even real transforms can combine the two mirrored ends in parallel.

A 128-bit vector can also hold the same bin from independent rows or neighboring columns. Incomplete batches finish with the single-transform kernel. The plan reports its preferred group size through `wtfft_batch_width`. For some odd prime factors up to 109, the planner pairs each input with its reflection and shares the cosine and sine sums between opposite frequencies. A second odd prime factor up to 61 can be handled by the last stage. Rader and Bluestein remain available for larger factors.

The 128-bit kernels require target support for SSE2, Arm NEON or WebAssembly SIMD at compile time. For Emscripten, pass `-msimd128` when compiling and linking. The resulting module requires a SIMD-capable runtime. For a scalar build, pass both `-DWTFFT_SIMD128=OFF` and `-DWTFFT_AVX2=OFF`. A compiler may still auto-vectorize loops.

On x86-64, GCC and Clang can compile separate AVX2/FMA kernels. The CPU check runs in the baseline translation unit. Pass `-DWTFFT_AVX2=OFF` to exercise the portable path or `-DWTFFT_TUNE_NATIVE=ON` for local instruction scheduling.

The AVX2 planner uses packed vectors for powers of two and selected mixed lengths, including 48,000 samples. Interleaved kernels can decompose composite lengths and transform only the unsupported factor by convolution. For selected real and complex batches, a vector holds the same bin in four independent double-precision rows or eight single-precision rows. A row containing NaNs or a very loud signal therefore cannot contaminate its neighbors. Multidimensional transforms use adjacent columns in tiles.

Short smooth transforms use fixed schedules. Fused radix-6, radix-8 and radix-10 stages save intermediate reads and writes. The Good–Thomas index map removes the internal rotations in radix 6, 10 and 15. Some initial stages combine a two- or four-point butterfly with a coprime odd factor. For selected short single-precision lengths, a packet holds four bins from each of two columns through the intermediate stages. For some prime factors the planner processes several independent Rader convolutions in parallel, including groups that fill only part of a vector.

Odd real transforms can split into a shorter real transform and several complex transforms. For batched real transforms, the grouped kernel starts with the largest supported odd factor and keeps only the independent bins between stages. The inverse traverses those stages in reverse and combines conjugate pairs directly for its final three- or five-point transform.

Large smooth transforms can split into column and row transforms with a tiled transpose. Large double-precision real power-of-two transforms combine mirrored rows before writing the compact output.

For large Bluestein transforms, the AVX2 planner can keep the chirp spectrum in a transposed layout. It fuses the input chirp with the initial column loads, skips known zeros in the first butterfly, and applies the product between forward and inverse row transforms. The final column pass writes only requested bins. The compact real path uses the same layout and handles DC separately.

Odd-length type IV cosine and sine transforms use a signed permutation of the input, one real FFT of length N and a final sum and difference for each independent frequency. Even-length type IV transforms use an N/2 complex FFT. The logical normalization length stays 2N. Multiple rows or strided columns can share a vectorized transform for all four types.

For a one-axis plan the Python adapter passes evenly spaced rows directly through the buffer protocol. It can read the real part of interleaved input, as used by windowed audio, one group at a time. More general layouts use a contiguous copy.

The implementation uses floating-point operations and rounds intermediate results. Runtime and theoretical circuit counts measure different properties.
