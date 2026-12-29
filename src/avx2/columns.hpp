#pragma once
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

// DIF with the same bin of L independent transforms in each packet.
// Each stage scatters its output digit below the previous ones. The last
// stage has no phase factors and all bins are then in natural order.
template <class T> struct Column {
  using Layout = Tile<T>;
  using Z = typename Layout::Z;
  struct Stage {
    int w, r;
    std::vector<Pair<T>> roots;
    Stage(int n, int w, int r) : w(w), r(r) {
      int count = n / (r * w);
      roots.reserve(count * (r - 1));
      for (int j = 0; j < count; j++)
        for (int k = 1; k < r; k++)
          roots.push_back(Pair<T>::root(j * k, n / w));
    }
  };
  int n;
  std::vector<Stage> stages;
  std::unique_ptr<Z[]> first, second;
  explicit Column(int n) : n(n), first(new Z[n]), second(new Z[n]) {
    int width = 1;
    // Keep radix-four groups intact. Fuse a remaining factor of two
    // with a three or a five to avoid an entire read and write pass.
    for (int r : {4, 6, 10, 3, 5, 7, 11, 13, 2})
      while (n / width % r == 0) {
        stages.emplace_back(n, width, r);
        width *= r;
      }
  }
  template <int R, bool First = false, bool Last = false>
  void run(const Stage &p, const Z *__restrict x, Z *__restrict y) const {
    const int step = n / R;
    const int w = First ? 1 : Last ? step : p.w;
    auto roots = p.roots.data();
    for (int j = 0; j < step; j += w) {
      for (int t = 0; t < w; t++) {
        Z z[R];
        for (int l = 0; l < R; l++)
          z[l] = x[j + t + l * step];
        lane::dft<R>(z);
        y[j * R + t] = z[0];
        for (int l = 1; l < R; l++) {
          if constexpr (!Last)
            z[l] = lane::rotate(z[l], roots[l - 1]);
          y[j * R + t + l * w] = z[l];
        }
      }
      roots += R - 1;
    }
  }
  template <bool First, bool Last>
  void pass(const Stage &p, const Z *x, Z *y) const {
#define RADIX(R)                                                                    \
  case R:                                                                           \
    return run<R, First, Last>(p, x, y)
    switch (p.r) {
      RADIX(2);
      RADIX(3);
      RADIX(4);
      RADIX(5);
      RADIX(6);
      RADIX(7);
      RADIX(10);
    case 11:
      return run<11>(p, x, y);
    case 13:
      return run<13>(p, x, y);
    }
#undef RADIX
  }
  Z *apply(const Z *input) {
    // The input may be the first work buffer. The first pass always
    // writes to the second buffer before the first can be reused.
    Z *a = second.get(), *b = first.get();
    if (stages.size() == 1) {
      pass<true, true>(stages.front(), input, a);
      return a;
    }
    pass<true, false>(stages[0], input, a);
    for (size_t k = 1; k < stages.size(); k++) {
      if (k + 1 == stages.size())
        pass<false, true>(stages[k], a, b);
      else
        pass<false, false>(stages[k], a, b);
      std::swap(a, b);
    }
    return a;
  }
};
} // namespace wtfft::columns
