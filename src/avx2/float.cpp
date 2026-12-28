#include "final8.hpp"
#include "single.hpp"
#include <vector>
namespace wtfft {
namespace {
using namespace single;
// DIT with eight complex bins per vector pair. The first two stages turn
// interleaved samples into separate real and imaginary lanes. Only the
// last stage converts back. Exchange real/imag at both ends for sign -1.
class Single final : public Kernel<float>, private Pack {
  struct Roots {
    Z b, c, d;
  };
  int n;
  bool swap;
  float factor;
  std::vector<Roots> weights;
  std::vector<Z> last, work;

  template <int N, int W, bool Swap, bool Scale>
  static inline __attribute__((always_inline)) void
  pass(Z *__restrict src, Z *__restrict dst, float *__restrict y, const Roots *w,
       const Z *end, V scale) {
    constexpr int width = W / 8;
    if constexpr (8 * W == N && N >= 512) {
      columns::final8<width, Swap, Scale>(src, y, end, scale);
    } else if constexpr (2 * W == N) {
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
      Pair4 pair = start4<Swap>(x + 8 * t, N);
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
      start<Swap>(x, a, N);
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
      weights.push_back(
          {phases(0, 1, 16, true), phases(0, 2, 16, true), phases(0, 3, 16, true)});
    for (; w <= n / 4 && (n < 512 || w * 8 != n); w *= 4)
      for (int k = 0; k < w; k += 8)
        weights.push_back(
            {phases(k, 1, 4 * w), phases(k, 2, 4 * w), phases(k, 3, 4 * w)});
    if (w * 8 == n) {
      last.reserve(7 * w / 8);
      for (int k = 0; k < w; k += 8)
        for (int t = 1; t <= 7; t++)
          last.push_back(phases(k, t, n));
    } else if (w < n)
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
