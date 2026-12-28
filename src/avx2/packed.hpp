#pragma once
#include "fft.hpp"
#include "final8.hpp"

namespace wtfft::simd {
// Four-point decimation in time. Pack pairs of adjacent inputs before the
// first transpose. The other passes keep the low digit in order 0,2,1,3.
template <bool Swap>
inline __attribute__((always_inline)) void packed_pair(const double *__restrict in,
                                                       Z *__restrict dst, int n) {
  V a = _mm256_loadu_pd(in);
  V b = _mm256_loadu_pd(in + n / 2);
  V c = _mm256_loadu_pd(in + n);
  V d = _mm256_loadu_pd(in + 3 * n / 2);
  V e = a + c, f = a - c, g = b + d, h = _mm256_permute_pd(b - d, 5);
  V r = e + g, t = e - g;
  V u = _mm256_addsub_pd(f, h), v = _mm256_addsub_pd(f, -h);
  // Reversing the odd bins gives the negative first stage. Exchange
  // its real and imaginary parts to feed the positive inner stages.
  if constexpr (Swap)
    std::swap(u, v);
  V r0 = _mm256_unpacklo_pd(r, t), i0 = _mm256_unpackhi_pd(r, t);
  V r1 = _mm256_unpacklo_pd(u, v), i1 = _mm256_unpackhi_pd(u, v);
  dst[0] = exchange<Swap>(
      {_mm256_permute2f128_pd(r0, r1, 0x20), _mm256_permute2f128_pd(i0, i1, 0x20)});
  dst[1] = exchange<Swap>(
      {_mm256_permute2f128_pd(r0, r1, 0x31), _mm256_permute2f128_pd(i0, i1, 0x31)});
}

class Packed {
  struct Roots {
    Z b, c, d;
  };
  std::vector<Roots> weights;
  std::vector<Z> tail, scratch;

  static Z phases(int k, int multiplier, int length) {
    double table[8];
    for (int lane = 0; lane < 4; ++lane) {
      auto z = root((k + lane) * multiplier, length);
      table[2 * lane] = z.c;
      table[2 * lane + 1] = z.s;
    }
    return load(table);
  }

  template <int N, bool Swap>
  static inline __attribute__((always_inline)) void
  start(const double *__restrict in, Z *__restrict dst) {
    for (int j = 0; j < N / 8; j++)
      packed_pair<Swap>(in + 4 * j, dst + 2 * j, N);
  }

  template <bool Recover>
  static inline __attribute__((always_inline)) void combine(Z &a, Z &b, Z &c, Z &d,
                                                            const Roots &w) {
    Z u = times(b, w.b), z = times(d, w.d), f, g;
    if constexpr (Recover) {
      // Fold the even rotation into f = a + w.c*c. Its other endpoint
      // g = 2*a - f needs one FMA per component, saving two operations.
      f = {_mm256_fnmadd_pd(c.i, w.c.i, _mm256_fmadd_pd(c.r, w.c.r, a.r)),
           _mm256_fmadd_pd(c.r, w.c.i, _mm256_fmadd_pd(c.i, w.c.r, a.i))};
      V two = _mm256_set1_pd(2.0);
      g = {_mm256_fmsub_pd(a.r, two, f.r), _mm256_fmsub_pd(a.i, two, f.i)};
    } else {
      Z v = times(c, w.c);
      f = {a.r + v.r, a.i + v.i};
      g = {a.r - v.r, a.i - v.i};
    }
    Z h = {u.r + z.r, u.i + z.i}, k = {u.r - z.r, u.i - z.i};
    a = {f.r + h.r, f.i + h.i};
    b = {g.r - k.i, g.i + k.r};
    c = {f.r - h.r, f.i - h.i};
    d = {g.r + k.i, g.i - k.r};
  }

  template <int N, int W, bool Swap, bool Scale>
  static inline __attribute__((always_inline)) void
  pass(Z *__restrict src, Z *__restrict dst, double *__restrict out,
       const Roots *__restrict w, const Z *__restrict last, double factor) {
    constexpr int width = W / 4;
    if constexpr (8 * W == N) {
      columns::final8<width, Swap, Scale>(src, out, last, _mm256_set1_pd(factor));
    } else if constexpr (2 * W == N) {
      for (int i = 0; i < width; ++i) {
        Z a = src[i], b = times(src[i + width], last[i]);
        output<Swap, Scale>(out + 8 * i, {a.r + b.r, a.i + b.i}, factor);
        output<Swap, Scale>(out + 8 * (i + width), {a.r - b.r, a.i - b.i}, factor);
      }
    } else {
      constexpr int stride = N / 16;
      for (int j = 0; j < stride; j += width) {
        for (int i = 0; i < width; ++i) {
          Z a = src[j + i], b = src[j + i + stride];
          Z c = src[j + i + 2 * stride], d = src[j + i + 3 * stride];
          combine<(N <= 128 || N == 512)>(a, b, c, d, w[i]);
          if constexpr (4 * W == N) {
            output<Swap, Scale>(out + 8 * i, a, factor);
            output<Swap, Scale>(out + 8 * (i + width), b, factor);
            output<Swap, Scale>(out + 8 * (i + 2 * width), c, factor);
            output<Swap, Scale>(out + 8 * (i + 3 * width), d, factor);
          } else {
            dst[4 * j + i] = a;
            dst[4 * j + i + width] = b;
            dst[4 * j + i + 2 * width] = c;
            dst[4 * j + i + 3 * width] = d;
          }
        }
      }
      if constexpr (4 * W < N)
        pass<N, 4 * W, Swap, Scale>(dst, src, out, w + width, last, factor);
    }
  }
  template <int N, bool Swap, bool Scale>
  inline void fixed(const double *x, double *y) {
    constexpr int size = N <= 128 ? N / 4 : 1;
    Z local[size], alt[size];
    Z *a = N <= 128 ? local : scratch.data();
    Z *b = N <= 128 ? alt : scratch.data() + N / 4;
    start<N, Swap>(x, a);
    pass<N, 4, Swap, Scale>(a, b, y, weights.data(), tail.data(), scale);
  }

public:
  int n;
  bool swap;
  double scale;
  explicit Packed(int length, bool exchange_io = false, double factor = 1.0)
      : n(length), swap(exchange_io), scale(factor) {
    if (n < 16 || n > 2048 || (n & (n - 1)))
      throw std::invalid_argument("packed length");
    if (n > 128)
      scratch.resize(n / 2);
    weights.reserve(n / 12);
    int width = 4;
    for (; width <= n / 4 && 8 * width != n; width *= 4)
      for (int i = 0; i < width; i += 4)
        weights.push_back({phases(i, 1, width * 4), phases(i, 2, width * 4),
                           phases(i, 3, width * 4)});
    if (width * 8 == n) {
      tail.reserve(7 * width / 4);
      for (int k = 0; k < width; k += 4)
        for (int t = 1; t <= 7; t++)
          tail.push_back(phases(k, t, n));
    } else if (width < n) {
      tail.reserve(width / 4);
      for (int i = 0; i < width; i += 4)
        tail.push_back(phases(i, 1, 2 * width));
    }
  }
  template <bool Swap, bool Scale> void run(const double *x, double *y) {
    switch (n) {
    case 16:
      return fixed<16, Swap, Scale>(x, y);
    case 32:
      return fixed<32, Swap, Scale>(x, y);
    case 64:
      return fixed<64, Swap, Scale>(x, y);
    case 128:
      return fixed<128, Swap, Scale>(x, y);
    case 256:
      return fixed<256, Swap, Scale>(x, y);
    case 512:
      return fixed<512, Swap, Scale>(x, y);
    case 2048:
      return fixed<2048, Swap, Scale>(x, y);
    case 1024:
      return fixed<1024, Swap, Scale>(x, y);
    }
  }
  void execute(const double *x, double *y) {
    if (swap) {
      if (scale == 1.0)
        return run<true, false>(x, y);
      return run<true, true>(x, y);
    }
    if (scale == 1.0)
      return run<false, false>(x, y);
    run<false, true>(x, y);
  }
  size_t bytes() const {
    return weights.capacity() * sizeof(Roots) +
           (tail.capacity() + scratch.capacity()) * sizeof(Z);
  }
};
} // namespace wtfft::simd
