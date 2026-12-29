#pragma once
#include "kernel.hpp"
#include "rader.hpp"
#include "whatthefft.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace wtfft {
// One forward plan suffices for circular convolution. Conjugating the
// pointwise product before the second FFT gives the conjugated result.
// Fold its 1/m normalization into the fixed filter spectrum at plan time.
template <class T> class Convolution {
  int m;
  KernelPtr<T> fft;
  std::vector<T> spectrum;

public:
  std::vector<T> work;
  explicit Convolution(int m)
      : m(m), fft(complex_plan<T>(m, -1, T(1))), spectrum(2 * m), work(2 * m) {}
  void prepare(T scale) {
    fft->run(work.data(), spectrum.data());
    for (auto &x : spectrum)
      x *= scale / T(m);
  }
  void finish() {
    auto a = work.data();
    pointwise<Product::conjugate_output>(a, spectrum.data(), a, m);
    fft->run(a, a);
  }
  void transform() { fft->run(work.data(), work.data()); }
};

// Rader's permutation turns a prime length into a cyclic convolution
// with one fewer point. Use it only when the smaller transform factors
// entirely into native radices.
template <class T> class Rader final : public Kernel<T> {
  using Z = Pair<T>;
  int m;
  T scale;
  std::vector<int> index;
  Convolution<T> convolution;

public:
  static bool available(int n) {
    // Below one full packed float kernel, a padded convolution can
    // avoid scalar fallbacks for very small odd factors.
    return (sizeof(T) == 8 || n >= 32) && rader_eligible(n);
  }
  Rader(int n, int sign, T factor)
      : m(n - 1), scale(factor), index(rader_indices(n)), convolution(m) {
    for (int k = 0; k < m; k++)
      Z::root(sign * index[k], n).store(convolution.work.data() + 2 * k);
    convolution.prepare(T(1));
  }
  void run(const T *x, T *y) override {
    auto a = convolution.work.data();
    Z zero = Z::load(x);
    for (int k = 0; k < m; k++)
      Z::load(x + 2 * index[m - k]).store(a + 2 * k);
    convolution.transform();
    ((zero + Z::load(a)) * scale).store(y);
    convolution.finish();
    for (int k = 0; k < m; k++)
      ((zero + Z::load(a + 2 * k).conj()) * scale).store(y + 2 * index[k]);
  }
  const char *name() const noexcept override { return "rader"; }
};

#ifdef WTFFT_HAVE_AVX2
// The extra transpose starts paying for itself once a complex buffer is
// larger than the private caches. Keep the padded transform in range.
template <class T> inline bool use_blocked_filter(int support) {
  return support <= WTFFT_MAX_LENGTH &&
         size_t(support) * 2 * sizeof(T) >= (2u << 20) && has_avx2();
}
#endif

// Bluestein's two-sided chirp also handles the rectangular transform
// between n real samples and floor(n/2)+1 complex bins for odd n.
template <class T> class Bluestein final : public Kernel<T> {
  using Z = Pair<T>;
  int n, inputs, outputs;
  bool real, inverse;
  std::vector<T> chirp;
  // Exactly one representation is active. Only the standard path needs
  // a full workspace and a spectrum in natural order.
  std::optional<Convolution<T>> convolution;
#ifdef WTFFT_HAVE_AVX2
  std::unique_ptr<FusedConvolution<T>> blocked;
#endif

  static int padded_length(int support, bool compact) {
    int m = 1;
    while (m < support)
      m *= 2;
#ifdef WTFFT_HAVE_AVX2
    if (use_blocked_filter<T>(support)) {
      // For the fused filter use a multiple of a square SIMD tile.
      // Prefer fewer non-binary digits for similarly sized plans.
      constexpr int L = 32 / sizeof(T);
      const int top = m;
      std::int64_t low = std::int64_t(m) * 100;
      for (int a = L * L, pa = 0; a <= top; a *= 3, ++pa) {
        for (int b = a, pb = pa; b <= top; b *= 5, pb += 2) {
          int len = b;
          while (len < support)
            len *= 2;
          auto cost = std::int64_t(len) * (100 + pb);
          if (cost < low) {
            low = cost;
            m = len;
          }
        }
      }
      return m;
    }
#endif
    // Choose a smaller 2/3/5-smooth convolution if the saved space
    // justifies the change from a power of two. Keep full SIMD groups.
    int limit = compact ? 7 * m / 8 : 3 * m / 4;
    if (m >= 256 && support <= limit) {
      for (int a = 16; a <= limit; a *= 3)
        for (int b = a; b <= limit; b *= 5) {
          int length = b;
          while (length < support)
            length *= 2;
          if (length <= limit)
            m = std::min(m, length);
        }
    }
    return m;
  }
  template <bool ComplexInput, bool ComplexOutput> void apply(const T *in, T *out) {
    auto a = convolution->work.data();
    if constexpr (!ComplexInput) {
      for (int j = 0; j < n; j++)
        (Z::load(chirp.data() + 2 * j) * in[j]).store(a + 2 * j);
    } else {
      pointwise<Product::plain>(in, chirp.data(), a, inputs);
      if constexpr (!ComplexOutput) {
        // For an odd inverse only DC lacks a conjugate partner.
        a[0] = in[0] * T(.5);
        a[1] = 0;
      }
    }
    std::fill(convolution->work.begin() + 2 * inputs, convolution->work.end(), T(0));
    convolution->transform();
    convolution->finish();
    if constexpr (ComplexOutput) {
      pointwise<Product::conjugate_input>(a, chirp.data(), out, outputs);
      if constexpr (!ComplexInput)
        out[1] = 0;
    } else {
      for (int j = 0; j < n; j++) {
        auto u = Z::load(a + 2 * j), v = Z::load(chirp.data() + 2 * j);
        out[j] = T(2) * (u.r * v.r + u.i * v.i);
      }
    }
  }

public:
  Bluestein(int n, int sign, T factor, bool compact = false)
      : n(n), inputs(compact && sign > 0 ? n / 2 + 1 : n),
        outputs(compact && sign < 0 ? n / 2 + 1 : n), real(compact),
        inverse(sign > 0), chirp(2 * n) {
    const int m = padded_length(inputs + outputs - 1, compact);
#ifdef WTFFT_HAVE_AVX2
    if (use_blocked_filter<T>(inputs + outputs - 1))
      blocked = convolution_plan<T>(m, inputs, outputs);
    std::vector<T> temp;
    if (blocked)
      temp.resize(2 * m);
    else
      convolution.emplace(m);
    auto &work = blocked ? temp : convolution->work;
#else
    auto &work = convolution.emplace(m).work;
#endif
    for (int j = 0; j < n; j++) {
      int k = int((std::int64_t(j) * j) % (2 * n));
      auto v = Z::root(sign * k, 2 * n);
      v.store(chirp.data() + 2 * j);
      auto w = v.conj();
      if (j < outputs)
        w.store(work.data() + 2 * j);
      if (j && j < inputs)
        w.store(work.data() + work.size() - 2 * j);
    }
#ifdef WTFFT_HAVE_AVX2
    if (blocked) {
      blocked->prepare(work.data(), factor);
      return;
    }
#endif
    convolution->prepare(factor);
  }
  void run(const T *x, T *y) override {
#ifdef WTFFT_HAVE_AVX2
    if (blocked)
      return blocked->apply(x, chirp.data(), y, real, inverse);
#endif
    if (!real)
      apply<true, true>(x, y);
    else if (inverse)
      apply<true, false>(x, y);
    else
      apply<false, true>(x, y);
  }
  const char *name() const noexcept override {
    return real ? "bluestein-real" : "bluestein";
  }
};
} // namespace wtfft
