#include "packed.hpp"
#include "single.hpp"
#include <cstdint>
namespace wtfft {
namespace {
using simd::load;
using simd::output;
using simd::times;
using single::rotate;

// The first pass packs four double or eight float bins in the order
// needed by the final interleaved stores. Intermediate Stockham stages
// keep separate real and imaginary vectors for all supported small radices.
template <class T> class Split final : public Kernel<T> {
  static constexpr int L = 32 / sizeof(T);
  using Z = lane::Complex<T>;
  int n;
  bool swap;
  T factor;
  struct Pass {
    int width, radix;
    std::vector<Z> w;
    Pass(int size, int r) : width(size / L), radix(r) {
      w.reserve(width * (r - 1));
      for (int i = 0; i < size; i += L)
        for (int k = 1; k < r; k++) {
          if constexpr (L == 8)
            w.push_back(single::Pack::phases(i, k, r * size));
          else {
            double row[8];
            for (int t = 0; t < 4; t++)
              Pair<double>::root(k * (i + t), r * size).store(row + 2 * t);
            w.push_back(load(row));
          }
        }
    }
  };
  std::vector<Pass> passes;
  std::vector<Z> tmp;

public:
  Split(int n, int sign, T scale)
      : n(n), swap(sign < 0), factor(scale), tmp(2 * n / L + (n >= 1024 ? 4 : 0)) {
    int width = L;
    // A fused radix saves a trip through both work arrays. Preserve
    // radix-four pairs unless two sixes, tens or eights fit together.
    while (width < n) {
      const int m = n / width;
      const bool unpaired = __builtin_ctz(m) % 2;
      int radix = 2;
      if (m % 6 == 0 && (unpaired || m % 36 == 0))
        radix = 6;
      else if (m % 10 == 0 && (unpaired || m % 100 == 0))
        radix = 10;
      else if (m % 8 == 0 && (unpaired || m % 64 == 0))
        radix = 8;
      else {
        for (int r : {3, 4, 5, 7, 11, 13})
          if (m % r == 0) {
            radix = r;
            break;
          }
      }
      passes.emplace_back(width, radix);
      width *= radix;
    }
  }

private:
  template <int R, bool Last, bool Swap, bool Scale, bool First = false>
  void pass(const Pass &p, const Z *__restrict x, Z *__restrict dst,
            T *__restrict out) {
    int w = First ? 1 : p.width, step = n / (L * R);
    if constexpr (Last)
      step = w;
    for (int j = 0; j < step; j += w) {
      const Z *__restrict weights = p.w.data();
      for (int i = 0; i < w; i++) {
        Z z[R];
        z[0] = x[j + i];
        for (int k = 1; k < R; k++) {
          if constexpr (L == 4)
            z[k] = times(x[j + i + k * step], weights[k - 1]);
          else
            z[k] = rotate(x[j + i + k * step], weights[k - 1]);
        }
        lane::dft<R>(z);
        for (int k = 0; k < R; k++) {
          if constexpr (Last) {
            if constexpr (L == 4)
              output<Swap, Scale>(out + 8 * (i + k * w), z[k], factor);
            else
              single::Pack::store<Swap, Scale>(out + 16 * (i + k * w), z[k],
                                               _mm256_set1_ps(factor));
          } else
            dst[R * j + i + k * w] = z[k];
        }
        weights += R - 1;
      }
      if constexpr (Last)
        break;
    }
  }
  template <bool Last, bool Swap, bool Scale, bool First = false>
  void stage(const Pass &p, const Z *src, Z *dst, T *out) {
    switch (p.radix) {
#define RADIX(K)                                                                    \
  case K:                                                                           \
    return pass<K, Last, Swap, Scale, First>(p, src, dst, out)
      RADIX(2);
      RADIX(3);
      RADIX(4);
      RADIX(5);
      RADIX(6);
      RADIX(7);
      RADIX(8);
      RADIX(10);
      RADIX(11);
      RADIX(13);
#undef RADIX
    }
  }
  template <bool Swap> void start(const T *x, Z *dst) const {
    if constexpr (L == 8)
      single::Pack::start<Swap>(x, dst, n);
    else {
      // For odd column counts the final two-column load repeats one
      // previous result. No load crosses a quarter boundary.
      for (int offset = 0; offset < n / 4; offset += 2) {
        int j = std::min(offset, n / 4 - 2);
        simd::packed_pair<Swap>(x + 2 * j, dst + j, n);
      }
    }
  }
  template <bool Swap> void execute(const T *x, T *y) {
    auto a = tmp.data(), b = a + n / L;
    // Loads at the same offset as a recent store on a different page
    // can stall the last pass. Move both work arrays by four cache lines
    // when the output starts immediately ahead of the final input.
    if (n >= 1024 && passes.back().width % 64 == 0) {
      auto src = (passes.size() & 1) ? a : b;
      auto delta = reinterpret_cast<std::uintptr_t>(y) -
                   reinterpret_cast<std::uintptr_t>(src);
      if (((delta + 32u) & 4095u) < 192) {
        a += 4;
        b += 4;
      }
    }
    start<Swap>(x, a);
    for (size_t j = 0; j + 1 < passes.size(); j++) {
      if (j == 0)
        stage<false, false, false, true>(passes[j], a, b, nullptr);
      else
        stage<false, false, false>(passes[j], a, b, nullptr);
      std::swap(a, b);
    }
    if (factor == 1)
      stage<true, Swap, false>(passes.back(), a, nullptr, y);
    else
      stage<true, Swap, true>(passes.back(), a, nullptr, y);
  }
  void run(const T *x, T *y) override {
    if (swap)
      execute<true>(x, y);
    else
      execute<false>(x, y);
  }
  const char *name() const noexcept override { return "avx2-split"; }
};
} // namespace
template <class T> KernelPtr<T> split_plan(int n, int sign, T scale) {
  // With fewer than three four-column groups the overhead of the
  // eight-bin float transpose can outweigh the vector arithmetic.
  if (sizeof(T) == 4 ? (n < 96 || n % 8) : (n < 8 || n % 4))
    return {};
  if (residual(n) != 1)
    return {};
  return std::make_unique<Split<T>>(n, sign, scale);
}
template KernelPtr<double> split_plan(int, int, double);
template KernelPtr<float> split_plan(int, int, float);
} // namespace wtfft
