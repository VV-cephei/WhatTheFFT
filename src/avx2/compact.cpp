#include "columns.hpp"
#include "packed.hpp"
#include "single.hpp"
#include <array>
#include <numeric>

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
  // When S has coprime small factors, the Good-Thomas index map
  // eliminates the twiddles between digits. The float kernel keeps
  // two columns per packet. Fuse its 3-by-5 and 6-by-5 cases.
  static constexpr int first_factor() {
    for (int r : {8, 6, 4, 3, 2})
      if (S % r == 0 && (S / r == 3 || S / r == 5 || S / r == 7 || S / r == 15) &&
          std::gcd(r, S / r) == 1)
        return r;
    return 1;
  }
  static constexpr int A = first_factor();
  static constexpr int B = S / A == 15 ? 3 : S / A;
  static constexpr int C = S / A == 15 ? 5 : 1;
  static constexpr bool coprime =
      A >= 2 && B >= 2 && (P == 1 ? S > 6 : A % 3 == 0 && B == 5);
  static_assert(!coprime || (S == A * B * C && (P == 1 || C == 1)));
  // Read at a*B*C+b*A*C+c*A*B modulo S. Bin k then has coordinates
  // (k%A, k%B, k%C) with no extra rotation between these transforms.
  static constexpr int index(int i) {
    int a = i % A, b = (i / A) % B, c = i / (A * B);
    return (a * B * C + b * A * C + c * A * B) % S;
  }
  static constexpr auto input_order() {
    std::array<int, S> p{};
    for (int i = 0; i < S; i++)
      p[i] = index(i);
    return p;
  }
  static constexpr auto output_order() {
    std::array<int, S> p{};
    for (int i = 0; i < S; i++)
      p[((i % A) * B + (i % B)) * C + i % C] = i;
    return p;
  }
  template <bool Swap>
  static Z *coprime_pass(Z *__restrict x, Z *__restrict b, T *__restrict y,
                         const Z *__restrict w) {
    static constexpr auto in = input_order();
    static constexpr auto output = output_order();
    for (int j = 0; j < B * C; j++) {
      for (int k = 0; k < P; k++) {
        Z a[A];
        for (int t = 0; t < A; t++) {
          int pos = in[A * j + t];
          a[t] = U::mul(x[P * pos + k], w[A * j + t]);
        }
        lane::dft<A>(a);
        for (int t = 0; t < A; t++)
          b[P * (B * C * t + j) + k] = a[t];
      }
    }
#pragma GCC unroll 8
    for (int i = 0; i < A; i++) {
      for (int j = 0; j < C; j++) {
        for (int k = 0; k < P; k++) {
          Z a[B];
          for (int t = 0; t < B; t++)
            a[t] = b[P * (i * B * C + B * j + t) + k];
          lane::dft<B>(a);
          for (int t = 0; t < B; t++) {
            if constexpr (C == 1) {
              int pos = output[i * B + t];
              if constexpr (P == 1)
                U::store(y + 8 * pos, Swap ? U::exchange(a[t]) : a[t]);
              else
                x[P * pos + k] = a[t];
            } else
              x[P * ((i * B + t) * C + j) + k] = a[t];
          }
        }
      }
    }
    if constexpr (C > 1) {
      static_assert(P == 1);
      for (int i = 0; i < A * B; i++) {
        Z a[C];
        for (int j = 0; j < C; j++)
          a[j] = x[i * C + j];
        lane::dft<C>(a);
        for (int t = 0; t < C; t++)
          U::store(y + 8 * output[i * C + t], Swap ? U::exchange(a[t]) : a[t]);
      }
    }
    return x;
  }
  bool swap;
  std::array<Z, S - 1 + coprime> weights;
  std::array<Z, P == 2 ? 3 * ((S + 1) / 2) : 0> last;
  static constexpr int radix(int n) {
    if (n == 7)
      return 7;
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
    Z *v;
    if constexpr (coprime)
      v = coprime_pass<Swap>(tmp, tmp + P * S, y, weights.data());
    else
      v = pass<1, Swap>(tmp, tmp + P * S, y, weights.data());
    if constexpr (P == 2) {
      for (int j = 0; j < S; j += 2) {
        // Repeat one group for odd S, keeping the final stores in range.
        int i = std::min(j, S - 2);
        Z z[4];
        single::Pack::interleave(v[2 * i], v[2 * i + 2], z[0], z[1]);
        single::Pack::interleave(v[2 * i + 1], v[2 * i + 3], z[2], z[3]);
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
    if constexpr (coprime) {
      for (int i = 0; i < S; i++) {
        if constexpr (P == 1) {
          T a[2 * L];
          for (int t = 0; t < L; t++)
            Pair<T>::root(index(i) * t, 4 * S).store(a + 2 * t);
          *w++ = U::load(a);
        } else
          *w++ = single::Pack::phases(0, index(i), 4 * S, true);
      }
    } else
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
      COMPACT(14);
      COMPACT(18);
      COMPACT(20);
      COMPACT(24);
      COMPACT(28);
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
      COMPACT(5);
      COMPACT(6);
      COMPACT(7);
      COMPACT(9);
      COMPACT(10);
      COMPACT(12);
      COMPACT(14);
      COMPACT(15);
      COMPACT(18);
      COMPACT(20);
      COMPACT(24);
      COMPACT(25);
      COMPACT(27);
      COMPACT(28);
      COMPACT(30);
    }
  }
#undef COMPACT
  return {};
}
template KernelPtr<float> compact_plan(int, int);
template KernelPtr<double> compact_plan(int, int);
} // namespace wtfft
