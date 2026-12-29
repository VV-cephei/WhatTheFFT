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
      int index = first ? k / 2 : lanes[k];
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
    // Gather neighboring columns in pairs. All four residues are
    // in bin order with lane pairs [0,0,1,1,2,2,3,3].
    auto ar = _mm256_shuffle_ps(r, u, 0x88), ai = _mm256_shuffle_ps(r, u, 0xdd);
    auto br = _mm256_shuffle_ps(t, v, 0x88), bi = _mm256_shuffle_ps(t, v, 0xdd);
    Z lo{_mm256_permute2f128_ps(ar, br, 0x20), _mm256_permute2f128_ps(ai, bi, 0x20)};
    Z hi{_mm256_permute2f128_ps(ar, br, 0x31), _mm256_permute2f128_ps(ai, bi, 0x31)};
    if constexpr (Swap) {
      std::swap(lo.r, lo.i);
      std::swap(hi.r, hi.i);
    }
    return {lo, hi};
  }

  static inline void join(Z a, Z b, Z &x, Z &y) {
    constexpr float c = 0.7071067811865475244f;
    b = rotate(b, {_mm256_setr_ps(1, 1, c, c, 0, 0, -c, -c),
                   _mm256_setr_ps(0, 0, c, c, 1, 1, c, c)});
    Z p = a + b, q = a - b;
    interleave(p, q, x, y);
  }

  // Finish the transpose with two in-lane shuffles per sample.
  static inline void interleave(Z p, Z q, Z &x, Z &y) {
    x = {_mm256_shuffle_ps(p.r, q.r, 0x88), _mm256_shuffle_ps(p.i, q.i, 0x88)};
    y = {_mm256_shuffle_ps(p.r, q.r, 0xdd), _mm256_shuffle_ps(p.i, q.i, 0xdd)};
  }

  template <bool Swap> static inline void start(const float *x, Z *dst, int N) {
    // The final group may overlap an earlier one. Reload columns
    // already computed to keep each load inside the input boundary.
    for (int j = 0; j < N / 8; j += 4) {
      int k = std::min(j, N / 8 - 4);
      Pair4 a = start4<Swap>(x + 2 * k, N), b = start4<Swap>(x + 2 * k + N / 4, N);
      join(a.a, b.a, dst[k], dst[k + 1]);
      join(a.b, b.b, dst[k + 2], dst[k + 3]);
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
