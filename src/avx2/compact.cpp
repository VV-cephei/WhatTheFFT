#include "columns.hpp"
#include "packed.hpp"
#include "single.hpp"
#include <array>

namespace wtfft {
namespace {
// A fixed schedule for short mixed-radix rows. In double precision a
// packet contains all four bins from one radix-four butterfly. A float
// packet holds four bins each from two columns. Keep those two columns
// together through the middle stages, interleaving just before the final
// radix-four pass. There is no need for an intermediate eight-bin pass.
template <class T, int S> class Compact final : public Kernel<T> {
  using U = columns::Tile<T>;
  using Z = typename U::Z;
  static constexpr int L = U::L, P = L / 4;
  static constexpr int N = S * P * L;
  bool swap;
  std::array<Z, S - 1> weights;
  std::array<Z, P == 2 ? 3 * ((S + 1) / 2) : 0> last;
  static constexpr int radix(int n) {
    if constexpr (P == 1) {
      if (n % 2 == 0 && __builtin_ctz(n) % 2)
        return n % 3 == 0 ? 6 : 2;
      if (n % 3 == 0)
        return 3;
    }
    if (n % 4 == 0)
      return 4;
    if (n % 3 == 0)
      return 3;
    if (n % 5 == 0)
      return 5;
    return 2;
  }
  template <int W, bool Swap>
  static inline __attribute__((always_inline)) Z *
  pass(Z *__restrict a, Z *__restrict b, T *__restrict y, const Z *__restrict w) {
    constexpr int R = radix(S / W), step = S / R;
    static_assert(S % (W * R) == 0);
    for (int j = 0; j < step; j += W)
      for (int i = 0; i < W; i++)
        for (int t = 0; t < P; t++) {
          Z z[R];
          z[0] = a[P * (j + i) + t];
          for (int k = 1; k < R; k++)
            z[k] = U::mul(a[P * (j + i + k * step) + t], w[i * (R - 1) + k - 1]);
          lane::dft<R>(z);
          for (int k = 0; k < R; k++) {
            if constexpr (P == 1 && W * R == S)
              U::store(y + 8 * (i + k * W), Swap ? U::exchange(z[k]) : z[k]);
            else
              b[P * (R * j + i + k * W) + t] = z[k];
          }
        }
    if constexpr (W * R < S)
      return pass<W * R, Swap>(b, a, y, w + W * (R - 1));
    return b;
  }
  template <bool Swap> void execute(const T *x, T *y) {
    Z tmp[2 * S * P];
    if constexpr (P == 1) {
      for (int i = 0; i < S; i += 2)
        simd::packed_pair<Swap>(x + 2 * i, tmp + i, N);
    } else {
      for (int i = 0; i < S; i++) {
        auto z = single::Pack::start4<Swap>(x + 8 * i, N);
        tmp[2 * i] = z.a;
        tmp[2 * i + 1] = z.b;
      }
    }
    Z *v = pass<1, Swap>(tmp, tmp + P * S, y, weights.data());
    if constexpr (P == 2) {
      for (int j = 0; j < S; j += 2) {
        // Repeat one group for odd S, keeping the final stores in range.
        int i = std::min(j, S - 2);
        Z z[4];
        single::Pack::interleave(v[2 * i], v[2 * i + 2], z[0], z[2]);
        single::Pack::interleave(v[2 * i + 1], v[2 * i + 3], z[1], z[3]);
        for (int k = 1; k < 4; k++)
          z[k] = U::mul(z[k], last[3 * (j / 2) + k - 1]);
        lane::dft<4>(z);
        for (int k = 0; k < 4; k++)
          U::store(y + 8 * (i + k * S), Swap ? U::exchange(z[k]) : z[k]);
      }
    }
  }

public:
  explicit Compact(int sign) : swap(sign < 0) {
    Z *w = weights.data();
    for (int width = 1; width < S;) {
      int r = radix(S / width);
      for (int i = 0; i < width; i++)
        for (int k = 1; k < r; k++) {
          if constexpr (P == 1) {
            T a[2 * L];
            for (int t = 0; t < L; t++)
              Pair<T>::root(k * (4 * i + t), 4 * r * width).store(a + 2 * t);
            *w++ = U::load(a);
          } else
            *w++ = single::Pack::phases(4 * i, k, 4 * r * width, true);
        }
      width *= r;
    }
    if constexpr (P == 2)
      for (int j = 0; j < S; j += 2)
        for (int k = 1; k < 4; k++)
          last[3 * (j / 2) + k - 1] =
              single::Pack::phases(4 * std::min(j, S - 2), k, N);
  }
  void run(const T *x, T *y) override {
    if (swap)
      execute<true>(x, y);
    else
      execute<false>(x, y);
  }
  const char *name() const noexcept override { return "avx2-compact"; }
};
} // namespace
template <class T> KernelPtr<T> compact_plan(int n, int sign) {
  // Bound stack space to 8 KiB. Powers of two have dedicated codelets.
#define COMPACT(S)                                                                  \
  case S:                                                                           \
    return std::make_unique<Compact<T, S>>(sign)
  if constexpr (sizeof(T) == 8) {
    if (n % 8)
      return {};
    switch (n / 4) {
      COMPACT(6);
      COMPACT(10);
      COMPACT(12);
      COMPACT(18);
      COMPACT(20);
      COMPACT(24);
      COMPACT(30);
      COMPACT(36);
      COMPACT(40);
      COMPACT(48);
      COMPACT(50);
      COMPACT(54);
      COMPACT(60);
    }
  } else {
    if (n % 16)
      return {};
    switch (n / 16) {
      COMPACT(3);
      COMPACT(6);
      COMPACT(9);
      COMPACT(12);
      COMPACT(15);
      COMPACT(18);
      COMPACT(20);
      COMPACT(24);
      COMPACT(25);
      COMPACT(27);
      COMPACT(30);
    }
  }
#undef COMPACT
  return {};
}
template KernelPtr<float> compact_plan(int, int);
template KernelPtr<double> compact_plan(int, int);
} // namespace wtfft
