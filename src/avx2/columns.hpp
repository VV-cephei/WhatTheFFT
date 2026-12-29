#pragma once
#include "../simd/columns.hpp"
#include "lanes.hpp"
#include <algorithm>
#include <vector>

namespace wtfft::columns {
template <class T> struct Tile {
  using O = lane::Wide<T>;
  using V = typename O::V;
  using Z = lane::Complex<T>;
  static constexpr int L = sizeof(V) / sizeof(T);
  static inline Z load(const T *x) {
    auto a = O::load(x), b = O::load(x + L);
    if constexpr (L == 4)
      return {_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b)};
    else
      return {_mm256_shuffle_ps(a, b, 0x88), _mm256_shuffle_ps(a, b, 0xdd)};
  }
  template <bool Stream = false> static inline void store(T *y, Z z) {
    V a, b;
    if constexpr (L == 4) {
      a = _mm256_unpacklo_pd(z.r, z.i);
      b = _mm256_unpackhi_pd(z.r, z.i);
    } else {
      a = _mm256_unpacklo_ps(z.r, z.i);
      b = _mm256_unpackhi_ps(z.r, z.i);
    }
    if constexpr (Stream) {
      if constexpr (L == 4) {
        _mm256_stream_pd(y, a);
        _mm256_stream_pd(y + L, b);
      } else {
        _mm256_stream_ps(y, a);
        _mm256_stream_ps(y + L, b);
      }
    } else {
      O::store(y, a);
      O::store(y + L, b);
    }
  }
  static inline Z mul(Z a, Z b) {
    return {O::submul(a.r, b.r, a.i * b.i), O::madd(a.r, b.i, a.i * b.r)};
  }
  // Unpacking two interleaved registers permutes the sample positions.
  // Lanes in memory order are 0,2,1,3 or 0,1,4,5,2,3,6,7.
  static constexpr int map(int i) {
    constexpr int order[] = {0, 1, 4, 5, 2, 3, 6, 7};
    if constexpr (L == 4)
      return (i % 2) * 2 + i / 2;
    return order[i];
  }
  // Apply the two lane permutations as part of the transpose. A real
  // row already arrives in natural order.
  template <bool SrcNatural = false, bool DstNatural = false>
  static inline void transpose(const Z *src, Z *dst) {
    V r[L], i[L];
    for (int t = 0; t < L; t++) {
      auto z = src[DstNatural ? t : map(t)];
      r[t] = z.r;
      i[t] = z.i;
    }
    O::transpose(r);
    O::transpose(i);
    for (int t = 0; t < L; t++)
      dst[SrcNatural ? t : map(t)] = {r[t], i[t]};
  }
  static inline Z exchange(Z z) { return {z.i, z.r}; }
};

} // namespace wtfft::columns
