#pragma once
#include "lanes.hpp"
#include <algorithm>
namespace wtfft::single {
using V = __m256;
using Z = lane::Complex<float>;
inline Z rotate(Z a, Z w) {
  return {_mm256_fmsub_ps(a.r, w.r, a.i * w.i),
          _mm256_fmadd_ps(a.r, w.i, a.i * w.r)};
}

struct Pack {
  static Z phases(int offset, int mult, int n, bool first = false) {
    float r[8], i[8];
    // Each 128-bit half interleaves directly into natural order at the
    // stores. The first 16-point pass has two copies of a four-bin row.
    constexpr int lanes[] = {0, 1, 4, 5, 2, 3, 6, 7};
    for (int k = 0; k < 8; k++) {
      int index = first ? lanes[k] % 4 : lanes[k];
      auto z = Pair<float>::root((offset + index) * mult, n);
      r[k] = z.r;
      i[k] = z.i;
    }
    return {_mm256_loadu_ps(r), _mm256_loadu_ps(i)};
  }
  struct Pair4 {
    Z a, b;
  };
  template <bool Swap> static inline Pair4 start4(const float *x, int N) {
    auto a = _mm256_loadu_ps(x), b = _mm256_loadu_ps(x + N / 2);
    auto c = _mm256_loadu_ps(x + N), d = _mm256_loadu_ps(x + 3 * N / 2);
    V e = a + c, f = a - c, g = b + d, h = _mm256_permute_ps(b - d, 0xb1);
    V r = e + g, t = e - g, u = _mm256_addsub_ps(f, h), v = _mm256_addsub_ps(f, -h);
    if constexpr (Swap)
      std::swap(u, v);
    auto pack = [](V p, V q) {
      V a = _mm256_permute2f128_ps(p, q, 0x20),
        b = _mm256_permute2f128_ps(p, q, 0x31);
      V real = _mm256_shuffle_ps(a, b, 0x44), imag = _mm256_shuffle_ps(a, b, 0xee);
      if constexpr (Swap)
        return Z{imag, real};
      return Z{real, imag};
    };
    return {pack(_mm256_unpacklo_ps(r, u), _mm256_unpacklo_ps(t, v)),
            pack(_mm256_unpackhi_ps(r, u), _mm256_unpackhi_ps(t, v))};
  }

  static inline void join(Z a, Z b, Z &x, Z &y) {
    constexpr float c = 0.7071067811865475244f;
    b = rotate(b, {_mm256_setr_ps(1, c, 1, c, 0, -c, 0, -c),
                   _mm256_setr_ps(0, c, 0, c, 1, c, 1, c)});
    Z p = a + b, q = a - b;
    interleave(p, q, x, y);
  }

  // Interleave pairs of floats. The casts select a 64-bit shuffle and
  // never convert the samples to double precision.
  static inline void interleave(Z p, Z q, Z &x, Z &y) {
    x = {_mm256_castpd_ps(
             _mm256_unpacklo_pd(_mm256_castps_pd(p.r), _mm256_castps_pd(q.r))),
         _mm256_castpd_ps(
             _mm256_unpacklo_pd(_mm256_castps_pd(p.i), _mm256_castps_pd(q.i)))};
    y = {_mm256_castpd_ps(
             _mm256_unpackhi_pd(_mm256_castps_pd(p.r), _mm256_castps_pd(q.r))),
         _mm256_castpd_ps(
             _mm256_unpackhi_pd(_mm256_castps_pd(p.i), _mm256_castps_pd(q.i)))};
  }

  template <bool Swap> static inline void start(const float *x, Z *dst, int N) {
    // The final group may overlap an earlier one. Reload columns
    // already computed to keep each load inside the input boundary.
    for (int j = 0; j < N / 8; j += 4) {
      int k = std::min(j, N / 8 - 4);
      Pair4 a = start4<Swap>(x + 2 * k, N), b = start4<Swap>(x + 2 * k + N / 4, N);
      join(a.a, b.a, dst[k], dst[k + 2]);
      join(a.b, b.b, dst[k + 1], dst[k + 3]);
    }
  }

  template <bool Swap, bool Scale> static inline void store(float *y, Z a, V scale) {
    if constexpr (Swap)
      std::swap(a.r, a.i);
    if constexpr (Scale) {
      a.r *= scale;
      a.i *= scale;
    }
    auto lo = _mm256_unpacklo_ps(a.r, a.i), hi = _mm256_unpackhi_ps(a.r, a.i);
    _mm256_storeu_ps(y, lo);
    _mm256_storeu_ps(y + 8, hi);
  }
};
} // namespace wtfft::single
