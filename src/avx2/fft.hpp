#pragma once
#include "lanes.hpp"
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

namespace wtfft::simd {
using V = __m256d;
using Z = lane::Complex<double>;
template <int R> inline void butterfly(Z *a);
#include "codelets.inc"
inline Z times(Z a, Z w) {
  return {_mm256_fmsub_pd(a.r, w.r, a.i * w.i),
          _mm256_fmadd_pd(a.r, w.i, a.i * w.r)};
}
// External layout is [r0,i0,r1,i1,...]. Internal vector order is 0,2,1,3.
inline Z load(const double *in) {
  V x = _mm256_loadu_pd(in), y = _mm256_loadu_pd(in + 4);
  return {_mm256_unpacklo_pd(x, y), _mm256_unpackhi_pd(x, y)};
}
inline void store(double *out, Z a) {
  _mm256_storeu_pd(out, _mm256_unpacklo_pd(a.r, a.i));
  _mm256_storeu_pd(out + 4, _mm256_unpackhi_pd(a.r, a.i));
}
// S(r + i t) = t + i r. Since S F(+) S = F(-), exchanging the components
// at the two boundaries changes direction without a conjugation pass.
template <bool Swap> inline Z exchange(Z a) {
  if constexpr (Swap)
    return {a.i, a.r};
  return a;
}
template <bool Swap, bool Scale>
inline void output(double *out, Z a, double factor) {
  if constexpr (Scale) {
    V v = _mm256_set1_pd(factor);
    a = {a.r * v, a.i * v};
  }
  store(out, exchange<Swap>(a));
}
inline void transpose(V &a, V &b, V &c, V &d) {
  V x = _mm256_unpacklo_pd(a, c), y = _mm256_unpackhi_pd(a, c);
  V z = _mm256_unpacklo_pd(b, d), w = _mm256_unpackhi_pd(b, d);
  a = _mm256_permute2f128_pd(x, z, 0x20);
  b = _mm256_permute2f128_pd(x, z, 0x31);
  c = _mm256_permute2f128_pd(y, w, 0x20);
  d = _mm256_permute2f128_pd(y, w, 0x31);
}
struct Weight {
  double c, s;
};
inline Weight root(int k, int n) {
  double theta = 6.283185307179586476925286766559 * (double(k) / n);
  return {std::cos(theta), std::sin(theta)};
}
struct Plan {
  int n, initial;
  bool swap_input = false, swap_output = false;
  double scale = 1.0;
  std::vector<Z> first, tmp, alt;
  std::vector<Weight> tw;
  std::vector<int> radices;
  explicit Plan(int length, std::vector<int> stages) : n(length), radices(stages) {

    if (n < 16 || (n & (n - 1)))
      throw std::invalid_argument("length");
    if (radices.empty())
      throw std::invalid_argument("empty plan");
    initial = radices.front();
    if ((initial != 4 && initial != 8 && initial != 16) || n < initial * 4)
      throw std::invalid_argument("initial radix");
    int remaining = n / initial;
    first.resize((initial - 1) * remaining / 4);
    tmp.resize(n / 4);
    alt.resize(n / 4);
    for (int k = 0; k < remaining; k += 4)
      for (int q = 1; q < initial; q++) {
        double side[8];
        for (int j = 0; j < 4; j++) {
          auto w = root(q * (k + j), n);
          side[2 * j] = w.c;
          side[2 * j + 1] = w.s;
        }
        first[k / 4 * (initial - 1) + q - 1] = load(side);
      }
    for (unsigned k = 1; k < radices.size(); k++) {
      int r = radices[k];
      if ((r != 2 && r != 4 && r != 8 && r != 16) || remaining < r)
        throw std::invalid_argument("radix");
      if (r != remaining)
        for (int j = 0; j < remaining / r; j++)
          for (int q = 1; q < r; q++)
            tw.push_back(root(q * j, remaining));
      remaining /= r;
    }
    if (remaining != 1)
      throw std::invalid_argument("incomplete plan");
  }
  template <int R, int Length, bool Swap>
  void first_pass(const double *__restrict in, Z *__restrict dest) const {
    for (int j = 0; j < (Length ? Length : n) / (R * 4); j++) {
      Z a[R];
      for (int q = 0; q < R; q++)
        a[q] =
            exchange<Swap>(load(in + 8 * j + q * ((Length ? Length : n) / R * 2)));
      butterfly<R>(a);
      for (int q = 1; q < R; q++)
        a[q] = times(a[q], first[(R - 1) * j + q - 1]);
      for (int g = 0; g < R / 4; g++) {
        Z *b = a + 4 * g;
        transpose(b[0].r, b[1].r, b[2].r, b[3].r);
        transpose(b[0].i, b[1].i, b[2].i, b[3].i);
        for (int q = 0; q < 4; q++)
          dest[j * R + q * (R / 4) + g] = b[q];
      }
    }
  }
  template <int R, int Length = 0> void start(const double *in, Z *dest) const {
    if (swap_input)
      return first_pass<R, Length, true>(in, dest);
    first_pass<R, Length, false>(in, dest);
  }
  template <int R, int Length = 0>
  void pass(const Z *__restrict src, Z *__restrict dst, int width,
            const Weight *__restrict w) const {
    int stride = (Length ? Length : n) / (4 * R);
    // All the rotations for the first group are the identity.
    for (int t = 0; t < width; t++) {
      Z a[R];
      for (int q = 0; q < R; q++)
        a[q] = src[q * stride + t];
      butterfly<R>(a);
      for (int q = 0; q < R; q++)
        dst[q * width + t] = a[q];
    }
    w += R - 1;
    for (int j = width; j < stride; j += width) {
      for (int t = 0; t < width; t++) {
        Z a[R];
        for (int q = 0; q < R; q++)
          a[q] = src[j + q * stride + t];
        butterfly<R>(a);
        dst[j * R + t] = a[0];
        for (int q = 1; q < R; q++) {
          auto z = w[q - 1];
          dst[j * R + q * width + t] =
              times(a[q], {_mm256_set1_pd(z.c), _mm256_set1_pd(z.s)});
        }
      }
      w += R - 1;
    }
  }
  template <int R, int Length, bool Swap, bool Scale>
  void last_pass(const Z *__restrict src, double *__restrict out) const {
    int stride = (Length ? Length : n) / (4 * R);
    for (int t = 0; t < stride; t++) {
      Z a[R];
      for (int q = 0; q < R; q++)
        a[q] = src[t + q * stride];
      butterfly<R>(a);
      for (int q = 0; q < R; q++)
        output<Swap, Scale>(out + 8 * (t + q * stride), a[q], scale);
    }
  }
  template <int R, int Length = 0> void finish(const Z *src, double *out) const {
    if (swap_output) {
      if (scale == 1.0)
        return last_pass<R, Length, true, false>(src, out);
      return last_pass<R, Length, true, true>(src, out);
    }
    if (scale == 1.0)
      return last_pass<R, Length, false, false>(src, out);
    last_pass<R, Length, false, true>(src, out);
  }
  void execute(const double *in, double *out) {
    auto src = tmp.data(), dst = alt.data();
    if (initial == 4)
      start<4>(in, src);
    else if (initial == 8)
      start<8>(in, src);
    else
      start<16>(in, src);
    int width = initial / 4;
    auto w = tw.data();
    for (unsigned k = 1; k < radices.size(); k++) {
      int r = radices[k];
      bool last = (r * width == n / 4);
#define STAGE(R)                                                                    \
  case R:                                                                           \
    if (last)                                                                       \
      return finish<R>(src, out);                                                   \
    if (width == 1)                                                                 \
      pass<R>(src, dst, 1, w);                                                      \
    else                                                                            \
      pass<R>(src, dst, width, w);                                                  \
    break
      switch (r) {
        STAGE(2);
        STAGE(4);
        STAGE(8);
        STAGE(16);
      }
#undef STAGE
      width *= r;
      w += (r - 1) * (n / 4 / width);
      std::swap(src, dst);
    }
  }
};
} // namespace wtfft::simd
