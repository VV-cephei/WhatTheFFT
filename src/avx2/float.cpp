#include "../kernel.hpp"
#include <algorithm>
#include <immintrin.h>
#include <vector>

namespace wtfft {
namespace {
using V = __m256;
struct Z {
  V r, i;
  Z operator+(Z b) const { return {r + b.r, i + b.i}; }
  Z operator-(Z b) const { return {r - b.r, i - b.i}; }
};
inline Z rotate(Z a, Z w) {
  return {_mm256_fmsub_ps(a.r, w.r, a.i * w.i),
          _mm256_fmadd_ps(a.r, w.i, a.i * w.r)};
}

// DIT with eight complex bins per vector pair. The first two stages turn
// interleaved samples into separate real and imaginary lanes. Only the
// last stage converts back. Exchange real/imag at both ends for sign -1.
class Single final : public Kernel<float> {
  static Z phases(int offset, int mult, int n) {
    float r[8], i[8];
    // Each 128-bit half interleaves directly into natural order at the
    // stores. The first 16-point pass has two copies of a four-bin row.
    constexpr int lanes[] = {0, 1, 4, 5, 2, 3, 6, 7};
    for (int k = 0; k < 8; k++) {
      int index = n == 16 ? lanes[k] % 4 : lanes[k];
      auto z = Pair<float>::root((offset + index) * mult, n);
      r[k] = z.r;
      i[k] = z.i;
    }
    return {_mm256_loadu_ps(r), _mm256_loadu_ps(i)};
  }
  struct Pair4 {
    Z a, b;
  };
  struct Roots {
    Z b, c, d;
  };
  int n;
  bool swap;
  float factor;
  std::vector<Roots> weights;
  std::vector<Z> last, work;

  template <int N, bool Swap> static inline Pair4 start4(const float *x) {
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

  template <int N, bool Swap> static inline void start(const float *x, Z *dst) {
    for (int k = 0; k < N / 32; k++) {
      Pair4 a = start4<N, Swap>(x + 8 * k), b = start4<N, Swap>(x + 8 * k + N / 4);
      join(a.a, b.a, dst[4 * k], dst[4 * k + 2]);
      join(a.b, b.b, dst[4 * k + 1], dst[4 * k + 3]);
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

  template <int N, int W, bool Swap, bool Scale>
  static inline __attribute__((always_inline)) void
  pass(Z *__restrict src, Z *__restrict dst, float *__restrict y, const Roots *w,
       const Z *end, V scale) {
    constexpr int width = W / 8;
    if constexpr (2 * W == N) {
      for (int i = 0; i < width; i++) {
        Z a = src[i], b = rotate(src[i + width], end[i]);
        store<Swap, Scale>(y + 16 * i, a + b, scale);
        store<Swap, Scale>(y + 16 * (i + width), a - b, scale);
      }
    } else {
      constexpr int stride = N / 32;
      for (int j = 0; j < stride; j += width)
        for (int i = 0; i < width; i++) {
          Z a = src[j + i], b = rotate(src[j + i + stride], w[i].b);
          Z c = rotate(src[j + i + 2 * stride], w[i].c),
            d = rotate(src[j + i + 3 * stride], w[i].d);
          Z f = a + c, g = a - c, h = b + d, k = b - d;
          Z u{g.r - k.i, g.i + k.r}, v{g.r + k.i, g.i - k.r};
          if constexpr (4 * W == N) {
            store<Swap, Scale>(y + 16 * i, f + h, scale);
            store<Swap, Scale>(y + 16 * (i + width), u, scale);
            store<Swap, Scale>(y + 16 * (i + 2 * width), f - h, scale);
            store<Swap, Scale>(y + 16 * (i + 3 * width), v, scale);
          } else {
            dst[4 * j + i] = f + h;
            dst[4 * j + i + width] = u;
            dst[4 * j + i + 2 * width] = f - h;
            dst[4 * j + i + 3 * width] = v;
          }
        }
      if constexpr (4 * W < N)
        pass<N, 4 * W, Swap, Scale>(dst, src, y, w + width, end, scale);
    }
  }

  template <int N, bool Swap>
  static inline void start16(const float *x, Z *src, Z *dst, const Roots *w) {
    for (int t = 0; t < N / 16; t++) {
      Pair4 pair = start4<N, Swap>(x + 8 * t);
      src[2 * t] = pair.a;
      src[2 * t + 1] = pair.b;
    }
    constexpr int stride = N / 32;
    for (int i = 0; i < stride; i++) {
      Z a = src[i], b = rotate(src[i + stride], w[0].b);
      Z c = rotate(src[i + 2 * stride], w[0].c),
        d = rotate(src[i + 3 * stride], w[0].d);
      Z f = a + c, g = a - c, h = b + d, k = b - d;
      Z u{g.r - k.i, g.i + k.r}, v{g.r + k.i, g.i - k.r};
      int j = 8 * (i / 2) + 2 * (i % 2);
      interleave(f + h, u, dst[j], dst[j + 4]);
      interleave(f - h, v, dst[j + 1], dst[j + 5]);
    }
  }
  template <int N, bool Swap> void execute(const float *x, float *y) {
    constexpr int size = N <= 128 ? N / 8 : 1;
    Z local[size], alt[size];
    Z *a = N <= 128 ? local : work.data();
    Z *b = N <= 128 ? alt : work.data() + N / 8;
    constexpr int width = N >= 64 ? 16 : 8;
    auto *w = weights.data();
    if constexpr (width == 16) {
      start16<N, Swap>(x, b, a, w);
      ++w;
    } else
      start<N, Swap>(x, a);
    if (factor == 1)
      pass<N, width, Swap, false>(a, b, y, w, last.data(), _mm256_setzero_ps());
    else
      pass<N, width, Swap, true>(a, b, y, w, last.data(), _mm256_set1_ps(factor));
  }
  template <bool Swap> void dispatch(const float *x, float *y) {
#define WTFFT_SINGLE(N)                                                             \
  case N:                                                                           \
    return execute<N, Swap>(x, y)
    switch (n) {
      WTFFT_SINGLE(32);
      WTFFT_SINGLE(64);
      WTFFT_SINGLE(128);
      WTFFT_SINGLE(256);
      WTFFT_SINGLE(512);
      WTFFT_SINGLE(1024);
      WTFFT_SINGLE(2048);
      WTFFT_SINGLE(4096);
      WTFFT_SINGLE(8192);
      WTFFT_SINGLE(16384);
      WTFFT_SINGLE(32768);
      WTFFT_SINGLE(65536);
    }
#undef WTFFT_SINGLE
  }

public:
  Single(int n, int sign, float factor) : n(n), swap(sign < 0), factor(factor) {
    if (n > 128)
      work.resize(n / 4);
    int w = n >= 64 ? 16 : 8;
    if (w == 16)
      weights.push_back({phases(0, 1, 16), phases(0, 2, 16), phases(0, 3, 16)});
    for (; w <= n / 4; w *= 4)
      for (int k = 0; k < w; k += 8)
        weights.push_back(
            {phases(k, 1, 4 * w), phases(k, 2, 4 * w), phases(k, 3, 4 * w)});
    if (w < n)
      for (int k = 0; k < w; k += 8)
        last.push_back(phases(k, 1, 2 * w));
  }
  void run(const float *x, float *y) override {
    if (swap)
      dispatch<true>(x, y);
    else
      dispatch<false>(x, y);
  }
  const char *name() const noexcept override { return "avx2-packed"; }
};
} // namespace
KernelPtr<float> single_plan(int n, int sign, float factor) {
  return std::make_unique<Single>(n, sign, factor);
}
} // namespace wtfft
