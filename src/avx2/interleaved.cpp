#include "../kernel.hpp"
#include "lanes.hpp"
#include "rader_group.hpp"
#include <algorithm>
#include <array>
#include <immintrin.h>
#include <type_traits>
#include <vector>

namespace wtfft {
namespace {
// Keep complex pairs together through the whole transform. One lane pair
// represents one complex number. The first pass transposes four outputs
// into the low digit and later passes never have to shuffle between lanes.
template <class T> struct Ops;

template <> struct Ops<float> {
  using V = __m256;
  static constexpr int lanes = 4;
  static V load(const float *p) { return _mm256_loadu_ps(p); }
  static void store(float *p, V v) { _mm256_storeu_ps(p, v); }
  static V madd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
  static V splat(float x) { return _mm256_set1_ps(x); }
  static V flip(V x) { return _mm256_permute_ps(x, 0xb1); }
  static V mirror(V x) {
    V r = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(x), 0x1b));
    return _mm256_xor_ps(r,
                         _mm256_setr_ps(0.f, -0.f, 0.f, -0.f, 0.f, -0.f, 0.f, -0.f));
  }
  static V rotate(V x, V w) {
    return _mm256_fmaddsub_ps(x, _mm256_moveldup_ps(w),
                              flip(x) * _mm256_movehdup_ps(w));
  }
  static V imaginary(V x, int sign) {
    V mask = _mm256_setr_ps(-0.f, 0.f, -0.f, 0.f, -0.f, 0.f, -0.f, 0.f);
    if (sign < 0)
      mask = _mm256_xor_ps(mask, splat(-0.f));
    return _mm256_xor_ps(flip(x), mask);
  }
  static void transpose(V *dest, const V *z) {
    auto a = _mm256_castps_pd(z[0]), b = _mm256_castps_pd(z[1]);
    auto c = _mm256_castps_pd(z[2]), d = _mm256_castps_pd(z[3]);
    auto e = _mm256_unpacklo_pd(a, b), f = _mm256_unpackhi_pd(a, b);
    auto g = _mm256_unpacklo_pd(c, d), h = _mm256_unpackhi_pd(c, d);
    dest[0] = _mm256_castpd_ps(_mm256_permute2f128_pd(e, g, 0x20));
    dest[1] = _mm256_castpd_ps(_mm256_permute2f128_pd(f, h, 0x20));
    dest[2] = _mm256_castpd_ps(_mm256_permute2f128_pd(e, g, 0x31));
    dest[3] = _mm256_castpd_ps(_mm256_permute2f128_pd(f, h, 0x31));
  }
  static void transpose(float *dest, const V *z) {
    V t[4];
    transpose(t, z);
    for (int i = 0; i < 4; i++)
      store(dest + 8 * i, t[i]);
  }
};
template <> struct Ops<double> {
  using V = __m256d;
  static constexpr int lanes = 2;
  static V load(const double *p) { return _mm256_loadu_pd(p); }
  static void store(double *p, V v) { _mm256_storeu_pd(p, v); }
  static V madd(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
  static V splat(double x) { return _mm256_set1_pd(x); }
  static V flip(V x) { return _mm256_permute_pd(x, 5); }
  static V mirror(V x) {
    V r = _mm256_permute2f128_pd(x, x, 1);
    return _mm256_xor_pd(r, _mm256_setr_pd(0., -0., 0., -0.));
  }
  static V rotate(V x, V w) {
    return _mm256_fmaddsub_pd(x, _mm256_movedup_pd(w),
                              flip(x) * _mm256_permute_pd(w, 15));
  }
  static V imaginary(V x, int sign) {
    V mask = sign < 0 ? _mm256_setr_pd(0., -0., 0., -0.)
                      : _mm256_setr_pd(-0., 0., -0., 0.);
    return _mm256_xor_pd(flip(x), mask);
  }
  static void transpose(double *dest, V *z) {
    store(dest, _mm256_permute2f128_pd(z[0], z[1], 0x20));
    store(dest + 4, _mm256_permute2f128_pd(z[2], z[3], 0x20));
    store(dest + 8, _mm256_permute2f128_pd(z[0], z[1], 0x31));
    store(dest + 12, _mm256_permute2f128_pd(z[2], z[3], 0x31));
  }
};

template <int R, class T> inline void small_dft(typename Ops<T>::V *z, int sign) {
  using O = Ops<T>;
  using V = typename O::V;
  static_assert(R == 2 || R == 3 || R == 4 || R == 5 || R == 7);
  if constexpr (R == 2) {
    V a = z[0];
    z[0] = a + z[1];
    z[1] = a - z[1];
  } else if constexpr (R == 3) {
    V a = z[1] + z[2], b = z[1] - z[2];
    V c = O::madd(O::splat(-0.5), a, z[0]);
    // Put the alternating signs on the constants, outside the data path.
    V d = O::flip(b) * O::imaginary(O::splat(0.86602540378443864676), sign);
    z[0] += a;
    z[1] = c + d;
    z[2] = c - d;
  } else if constexpr (R == 4) {
    V a = z[0] + z[2], b = z[0] - z[2], c = z[1] + z[3],
      d = O::imaginary(z[1] - z[3], sign);
    z[0] = a + c;
    z[2] = a - c;
    z[1] = b + d;
    z[3] = b - d;
  } else if constexpr (R == 5) {
    V a = z[1] + z[4], b = z[2] + z[3];
    V c = O::flip(z[1] - z[4]), d = O::flip(z[2] - z[3]);
    V f = O::madd(O::splat(-0.25), a + b, z[0]),
      g = O::splat(0.5590169943749474241) * (a - b);
    V s = O::imaginary(O::splat(0.95105651629515357212), sign),
      t = O::imaginary(O::splat(0.58778525229247312917), sign);
    V u = O::madd(c, s, d * t), v = O::madd(d, -s, c * t);
    z[0] += a + b;
    z[1] = (f + g) + u;
    z[4] = (f + g) - u;
    z[2] = (f - g) + v;
    z[3] = (f - g) - v;
  } else if constexpr (R == 7) {
    constexpr double c[] = {1,
                            0.62348980185873353053,
                            -0.22252093395631440429,
                            -0.90096886790241912624,
                            -0.90096886790241912624,
                            -0.22252093395631440429,
                            0.62348980185873353053};
    constexpr double s[] = {0,
                            0.78183148246802980871,
                            0.97492791218182360702,
                            0.43388373911755812048,
                            -0.43388373911755812048,
                            -0.97492791218182360702,
                            -0.78183148246802980871};
    V sums[3], diffs[3];
    for (int k = 0; k < 3; k++) {
      sums[k] = z[k + 1] + z[6 - k];
      diffs[k] = O::imaginary(z[k + 1] - z[6 - k], sign);
    }
    for (int j = 1; j <= 3; j++) {
      V a = z[0], b = O::splat(0);
      for (int k = 0; k < 3; k++) {
        a = O::madd(O::splat(c[j * (k + 1) % 7]), sums[k], a);
        b = O::madd(O::splat(s[j * (k + 1) % 7]), diffs[k], b);
      }
      z[j] = a + b;
      z[7 - j] = a - b;
    }
    z[0] += sums[0] + sums[1] + sums[2];
  }
}

template <int R, class T>
inline __attribute__((always_inline)) void odd(typename Ops<T>::V *z, int sign) {
  using O = Ops<T>;
  using V = typename O::V;
  constexpr int h = R / 2;
  V sums[h], diffs[h], dc = z[0];
  for (int k = 0; k < h; ++k) {
    sums[k] = z[k + 1] + z[R - 1 - k];
    diffs[k] = O::imaginary(z[k + 1] - z[R - 1 - k], sign);
    dc += sums[k];
  }
#pragma GCC unroll 6
  for (int j = 1; j <= h; ++j) {
    V a = z[0], b = O::splat(0);
#pragma GCC unroll 6
    for (int k = 0; k < h; k++) {
      int f = j * (1 + k) % R;
      int index = f > h ? R - f : f;
      T c = lane::Roots<R>::cosine[index], sn = lane::Roots<R>::sine[index];
      a = O::madd(sums[k], O::splat(c), a);
      b = O::madd(diffs[k], O::splat(f > h ? -sn : sn), b);
    }
    z[j] = a + b;
    z[R - j] = a - b;
  }
  z[0] = dc;
}
// For a short transform with exactly one interleaved packet per low
// digit, keep both samples of a double packet (or four floats) in the
// same register through all the odd stages. Expanding the rotations
// when constructing the plan removes two shuffles per multiplication.
template <class T, int S> class Short final : public Kernel<T> {
  using O = Ops<T>;
  using V = typename O::V;
  static constexpr int L = O::lanes;
  struct Phase {
    V c, s;
  };
  std::array<Phase, S - 1> rot;
  int sign;
  static constexpr int radix(int n) {
    return n % 3 == 0 ? 3 : n % 5 == 0 ? 5 : n % 7 == 0 ? 7 : n % 11 == 0 ? 11 : 13;
  }
  template <int W>
  static inline __attribute__((always_inline)) void
  pass(V *__restrict x, V *__restrict y, T *__restrict dst, const Phase *w,
       int sign) {
    constexpr int R = radix(S / W), step = S / R;
    static_assert(S % (W * R) == 0);
    for (int j = 0; j < step; j += W)
      for (int i = 0; i < W; i++) {
        V z[R];
        z[0] = x[j + i];
        for (int t = 1; t < R; t++) {
          V a = x[j + i + step * t];
          auto k = w[i * (R - 1) + t - 1];
          if constexpr (L == 2)
            z[t] = _mm256_fmaddsub_pd(a, k.c, O::flip(a) * k.s);
          else
            z[t] = _mm256_fmaddsub_ps(a, k.c, O::flip(a) * k.s);
        }
        if constexpr (R > 7)
          odd<R, T>(z, sign);
        else
          small_dft<R, T>(z, sign);
        for (int t = 0; t < R; t++) {
          if constexpr (W * R < S)
            y[j * R + i + W * t] = z[t];
          else
            O::store(dst + 2 * L * (i + W * t), z[t]);
        }
      }
    if constexpr (W * R < S)
      pass<W * R>(y, x, dst, w + W * (R - 1), sign);
  }

public:
  explicit Short(int sign) : sign(sign) {
    auto w = rot.data();
    for (int width = 1; width < S;) {
      const int r = radix(S / width);
      for (int j = 0; j < width; j++)
        for (int k = 1; k < r; k++) {
          T c[2 * L], s[2 * L];
          for (int t = 0; t < L; t++) {
            auto a = Pair<T>::root(sign * k * (L * j + t), L * r * width);
            c[2 * t] = c[2 * t + 1] = a.r;
            s[2 * t] = s[2 * t + 1] = a.i;
          }
          *w++ = {O::load(c), O::load(s)};
        }
      width *= r;
    }
  }
  void run(const T *x, T *y) override {
    V z[2 * S];
    // Repeat the last partial column group, staying inside the row.
    for (int j = 0; j < S; j += L) {
      int i = std::min(j, S - L);
      V a[L];
      for (int t = 0; t < L; t++)
        a[t] = O::load(x + 2 * (i + S * t));
      small_dft<L, T>(a, sign);
      if constexpr (L == 2) {
        z[i] = _mm256_permute2f128_pd(a[0], a[1], 0x20);
        z[i + 1] = _mm256_permute2f128_pd(a[0], a[1], 0x31);
      } else
        O::transpose(z + i, a);
    }
    pass<1>(z, z + S, y, rot.data(), sign);
  }
  const char *name() const noexcept override { return "avx2-short"; }
};

template <class T> KernelPtr<T> short_plan(int n, int sign) {
  // Odd 13-smooth widths from 5 through 127. The two work
  // arrays occupy less than 8 KiB of stack space combined.
  constexpr int L = Ops<T>::lanes;
  if (n % (2 * L) != L || n / L >= 128)
    return {};
#define SHORT(S)                                                                    \
  case S:                                                                           \
    return std::make_unique<Short<T, S>>(sign)
  switch (n / L) {
    SHORT(5);
    SHORT(7);
    SHORT(9);
    SHORT(11);
    SHORT(13);
    SHORT(15);
    SHORT(21);
    SHORT(25);
    SHORT(27);
    SHORT(33);
    SHORT(35);
    SHORT(39);
    SHORT(45);
    SHORT(49);
    SHORT(55);
    SHORT(63);
    SHORT(65);
    SHORT(75);
    SHORT(77);
    SHORT(81);
    SHORT(91);
    SHORT(99);
    SHORT(105);
    SHORT(117);
    SHORT(121);
    SHORT(125);
  }
#undef SHORT
  return {};
}

template <class T> class Interleaved final : public Kernel<T> {
  using O = Ops<T>;
  using V = typename O::V;
  static constexpr int L = O::lanes;
  struct Twiddle {
    V w;
  };
  struct Pass {
    int width, radix;
    std::vector<Twiddle> weights;
    Pass(int width, int radix, int sign) : width(width), radix(radix) {
      weights.reserve((width + L - 1) / L * (radix - 1));
      for (int i = 0; i < width; i += L)
        for (int k = 1; k < radix; k++) {
          T d[2 * L];
          for (int t = 0; t < L; t++)
            Pair<T>::root(sign * k * (std::min(i, width - L) + t), radix * width)
                .store(d + 2 * t);
          weights.push_back({O::load(d)});
        }
    }
  };
  int n, sign, first;
  T scale;
  std::vector<T> tmp;
  KernelPtr<T> inner;
  std::unique_ptr<PrimeStage<T>> columns;
  std::vector<Pass> passes;

  // Factor nine into two three-point transforms. Only the four
  // nontrivial products between their digits need a rotation.
  std::array<Pair<T>, 5> roots9;
  inline void nine(V *z) const {
    V a[3][3];
    for (int i = 0; i < 3; i++) {
      for (int k = 0; k < 3; k++)
        a[i][k] = z[i + 3 * k];
      small_dft<3, T>(a[i], sign);
      if (i)
        for (int j = 1; j < 3; j++) {
          auto r = roots9[i * j];
          a[i][j] = O::madd(O::imaginary(a[i][j], 1), O::splat(r.i),
                            a[i][j] * O::splat(r.r));
        }
    }
    for (int t = 0; t < 3; t++) {
      V b[] = {a[0][t], a[1][t], a[2][t]};
      small_dft<3, T>(b, sign);
      for (int k = 0; k < 3; k++)
        z[t + 3 * k] = b[k];
    }
  }
  // Good-Thomas for a 3 by 5 digit. Reading at 5*j+3*h gives bin
  // (k%3,k%5) without multiplying the intermediate rows by phases.
  inline __attribute__((always_inline)) void fifteen(V *z) const {
    V b[3][5];
    for (int h = 0; h < 5; h++) {
      V a[3];
      for (int j = 0; j < 3; j++)
        a[j] = z[(5 * j + 3 * h) % 15];
      small_dft<3, T>(a, sign);
      for (int j = 0; j < 3; j++)
        b[j][h] = a[j];
    }
    for (int j = 0; j < 3; j++)
      small_dft<5, T>(b[j], sign);
    for (int i = 0; i < 15; i++)
      z[i] = b[i % 3][i % 5];
  }
  template <int R> inline __attribute__((always_inline)) void butterfly(V *z) const {
    if constexpr (R <= 7)
      small_dft<R, T>(z, sign);
    else if constexpr (R == 9)
      nine(z);
    else if constexpr (R == 15)
      fifteen(z);
    else
      odd<R, T>(z, sign);
  }

  // The two low digits are coprime. Reading at j*U + l*R makes the two
  // transforms independent, with the output selected by (f%U, f%R).
  template <int U, int R>
  void start_coprime(const T *__restrict x, T *__restrict dest) const {
    static_assert((U == 2 || U == 4) && (R & 1) && L >= U);
    const int stride = n / (U * R);
    for (int t = 0; t < stride; t += L) {
      // Recompute the overlap for a partial final packet. The last
      // lane always stays inside its group, including for odd strides.
      const int i = std::min(t, stride - L);
      V a[U][R];
      for (int j = 0; j < R; j++) {
        V b[U];
        for (int l = 0; l < U; l++)
          b[l] = O::load(x + 2 * (i + ((j * U + l * R) % (U * R)) * stride));
        butterfly<U>(b);
        for (int l = 0; l < U; l++)
          a[l][j] = b[l];
      }
      for (int l = 0; l < U; l++)
        butterfly<R>(a[l]);
      if constexpr (L == 2) {
        for (int f = 0; f < U * R; f += 2) {
          V v = a[0][f % R], w = a[1][(f + 1) % R];
          O::store(dest + 2 * (i * U * R + f), _mm256_permute2f128_pd(v, w, 0x20));
          O::store(dest + 2 * ((i + 1) * U * R + f),
                   _mm256_permute2f128_pd(v, w, 0x31));
        }
      } else {
        for (int f = 0; f + 4 <= U * R; f += 4) {
          V v[4], w[4];
          for (int c = 0; c < 4; c++)
            v[c] = a[c % U][(f + c) % R];
          O::transpose(w, v);
          for (int c = 0; c < 4; c++)
            O::store(dest + 2 * ((i + c) * U * R + f), w[c]);
        }
        if constexpr (U == 2) {
          // Two bins remain per group. Transpose the two complex
          // vectors into four pairs without writing past the last one.
          auto u = _mm256_castps_pd(a[0][R - 2]), v = _mm256_castps_pd(a[1][R - 1]);
          auto e = _mm256_castpd_ps(_mm256_unpacklo_pd(u, v));
          auto o = _mm256_castpd_ps(_mm256_unpackhi_pd(u, v));
          T *z = dest + 2 * ((i + 1) * U * R - 2);
          _mm_storeu_ps(z, _mm256_castps256_ps128(e));
          _mm_storeu_ps(z + 2 * U * R, _mm256_castps256_ps128(o));
          _mm_storeu_ps(z + 4 * U * R, _mm256_extractf128_ps(e, 1));
          _mm_storeu_ps(z + 6 * U * R, _mm256_extractf128_ps(o, 1));
        }
      }
    }
  }

  void start2(const T *x, T *dest) const {
    int width = n / 2;
    for (int j = 0; j < width; j += L) {
      int i = std::min(j, width - L);
      auto a = O::load(x + 2 * i), b = O::load(x + n + 2 * i);
      auto c = a + b, d = a - b;
      if constexpr (L == 2) {
        O::store(dest + 4 * i, _mm256_permute2f128_pd(c, d, 0x20));
        O::store(dest + 4 * i + 4, _mm256_permute2f128_pd(c, d, 0x31));
      }
    }
  }
  void start4(const T *x, T *dest) const {
    int i = 0;
    for (; i + L <= n / 4; i += L) {
      V z[4];
      for (int k = 0; k < 4; k++)
        z[k] = O::load(x + 2 * (k * (n / 4) + i));
      butterfly<4>(z);
      O::transpose(dest + 8 * i, z);
    }
    // For example, a 1000-point float transform has two remaining columns.
    for (; i < n / 4; i++) {
      Pair<T> z[4];
      for (int k = 0; k < 4; k++)
        z[k] = Pair<T>::load(x + 2 * (k * (n / 4) + i));
      auto a = z[0] + z[2], b = z[0] - z[2], c = z[1] + z[3], d = z[1] - z[3];
      Pair<T> t = {-sign * d.i, sign * d.r};
      (a + c).store(dest + 8 * i);
      (b + t).store(dest + 8 * i + 2);
      (a - c).store(dest + 8 * i + 4);
      (b - t).store(dest + 8 * i + 6);
    }
  }
  template <int R> void start_odd(const T *x, T *dest) const {
    int stride = n / R;
    for (int t = 0; t < stride; t += L) {
      int i = std::min(t, stride - L);
      V z[R];
      for (int k = 0; k < R; k++)
        z[k] = O::load(x + 2 * (k * stride + i));
      butterfly<R>(z);
      T rows[R][2 * L];
      for (int k = 0; k < R; k++)
        O::store(rows[k], z[k]);
      for (int lane = 0; lane < L; lane++)
        for (int k = 0; k < R; k++)
          Pair<T>::load(rows[k] + 2 * lane).store(dest + 2 * ((i + lane) * R + k));
    }
  }

  template <int R, bool Scale, bool Tail>
  void stage(const Pass &p, const T *__restrict src, T *__restrict dst) const {
    const int stride = n / R, w = p.width;
    for (int j = 0; j < stride; j += w) {
      const auto *weights = p.weights.data();
      // If the width is odd, repeat part of the preceding tile so the
      // final vector ends exactly at the last element. The two arrays
      // are separate and the repeated stores have identical values.
      for (int t = 0; t < w; t += L) {
        int i = Tail ? std::min(t, w - L) : t;
        V a[R];
        a[0] = O::load(src + 2 * (j + i));
        for (int k = 1; k < R; k++)
          a[k] =
              O::rotate(O::load(src + 2 * (j + i + k * stride)), weights[k - 1].w);
        butterfly<R>(a);
        for (int k = 0; k < R; k++) {
          if constexpr (Scale)
            a[k] *= O::splat(scale);
          O::store(dst + 2 * (j * R + i + k * w), a[k]);
        }
        weights += R - 1;
      }
    }
  }
  template <bool Scale, bool Tail>
  void pass(const Pass &p, const T *src, T *dst) const {
    switch (p.radix) {
    case 15:
      return stage<15, Scale, Tail>(p, src, dst);
    case 2:
      return stage<2, Scale, Tail>(p, src, dst);
    case 3:
      return stage<3, Scale, Tail>(p, src, dst);
    case 4:
      return stage<4, Scale, Tail>(p, src, dst);
    case 5:
      return stage<5, Scale, Tail>(p, src, dst);
    case 7:
      return stage<7, Scale, Tail>(p, src, dst);
    case 9:
      return stage<9, Scale, Tail>(p, src, dst);
    case 11:
      return stage<11, Scale, Tail>(p, src, dst);
    case 13:
      return stage<13, Scale, Tail>(p, src, dst);
    }
  }

public:
  Interleaved(int n, int sign, T scale, int first)
      : n(n), sign(sign), first(first), scale(scale), tmp(4 * n) {
    // Cap the extra SIMD workspace. With a single partial packet,
    // the wide odd butterflies for 11 and 13 rarely pay for themselves.
    constexpr int width_lanes = 32 / sizeof(T);
    int groups = n / first;
    // Only an odd residual needs a separate column plan. An even
    // first radix here is always a built-in butterfly.
    if ((first & 1) && first > 13) {
      if ((direct_columns(first) && groups >= width_lanes) ||
          (first <= 4096 && groups > width_lanes / 2 && rader_eligible(first) &&
           (groups % width_lanes == 0 || groups >= 2 * width_lanes ||
            ((first - 1) % 11 && (first - 1) % 13))))
        columns =
            std::make_unique<PrimeStage<T>>(first, sign, groups >= width_lanes);
      else
        inner = complex_plan<T>(first, sign, T(1));
    }
    if (n % 9 == 0)
      for (int j : {1, 2, 4})
        roots9[j] = Pair<T>::root(sign * j, 9);
    int width = first;
    for (int r : {4, 15, 9, 3, 5, 7, 11, 13, 2}) {
      if (r == 9 && width < 4)
        continue;
      while ((n / width) % r == 0) {
        passes.emplace_back(width, r, sign);
        width *= r;
      }
    }
  }
  void run(const T *x, T *out) override {
    T *a = tmp.data(), *b = a + 2 * n;
    // Gather the large-factor subtransforms into the first Stockham
    // digit. The remaining 2/3/5/7/11/13 stages are ordinary SIMD passes.
    if (columns)
      columns->run(x, a, n / first);
    else if (inner) {
      int groups = n / first;
      for (int j = 0; j < groups; j++) {
        for (int k = 0; k < first; k++)
          Pair<T>::load(x + 2 * (k * groups + j)).store(b + 2 * k);
        inner->run(b, a + 2 * first * j);
      }
    }
    switch (first) {
    case 6:
      start_coprime<2, 3>(x, a);
      break;
    case 10:
      start_coprime<2, 5>(x, a);
      break;
    case 14:
      start_coprime<2, 7>(x, a);
      break;
    case 22:
      start_coprime<2, 11>(x, a);
      break;
    case 26:
      start_coprime<2, 13>(x, a);
      break;
    case 12:
      if constexpr (L == 4)
        start_coprime<4, 3>(x, a);
      break;
    case 20:
      if constexpr (L == 4)
        start_coprime<4, 5>(x, a);
      break;
    case 2:
      if constexpr (L == 2)
        start2(x, a);
      break;
    case 4:
      start4(x, a);
      break;
    case 5:
      start_odd<5>(x, a);
      break;
    case 7:
      start_odd<7>(x, a);
      break;
    case 9:
      start_odd<9>(x, a);
      break;
    case 11:
      start_odd<11>(x, a);
      break;
    case 13:
      start_odd<13>(x, a);
      break;
    }
    if (first % L == 0)
      finish<false>(a, b, out);
    else
      finish<true>(a, b, out);
  }
  template <bool Tail> void finish(T *a, T *b, T *out) {
    for (size_t j = 0; j + 1 < passes.size(); j++) {
      pass<false, Tail>(passes[j], a, b);
      std::swap(a, b);
    }
    if (scale == T(1))
      pass<false, Tail>(passes.back(), a, out);
    else
      pass<true, Tail>(passes.back(), a, out);
  }
  const char *name() const noexcept override { return "avx2-interleaved"; }
};
} // namespace

template <class T> KernelPtr<T> interleaved_plan(int n, int sign, T scale) {
  if (scale == T(1))
    if (auto result = short_plan<T>(n, sign))
      return result;
  if (auto result = split_plan(n, sign, scale))
    return result;
  const int rest = residual(n);
  if (rest != 1) {
    if (rest == n) {
      if (int p = column_factor(n))
        return std::make_unique<PrimePair<T>>(p, n / p, sign, scale);
      return {};
    }
    return std::make_unique<Interleaved<T>>(n, sign, scale, rest);
  }
  // Fuse the initial coprime digits to eliminate one twiddle pass
  // and one trip through scratch. Keep enough independent columns for
  // a full input packet. Limit a four-way transpose to 20 bins to
  // keep the number of live vectors small.
  constexpr int L = Ops<T>::lanes;
  if (n % 4 == 2 || (L == 4 && n % 8 == 4)) {
    const int u = (n % 4 == 2) ? 2 : 4;
    for (int r : {5, 3, 7, 11, 13}) {
      if (u == 4 && r > 5)
        break;
      if (n % r == 0 && n / (u * r) >= L)
        return std::make_unique<Interleaved<T>>(n, sign, scale, u * r);
    }
  }
  // At least one full vector must fit in each first-stage input group.
  // Radix 4 has a scalar cleanup loop for short transforms.
  int first = 0;
  if (n % 4 == 0)
    first = 4;
  else if (n % 2 == 0 && Ops<T>::lanes == 2)
    first = 2;
  else
    // Prefer a wider low digit when the following SIMD passes
    // otherwise have to repeat a large fraction of their last packet.
    for (int r : {9, 11, 13, 5, 7})
      if (n % r == 0 && n / r >= Ops<T>::lanes) {
        first = r;
        break;
      }
  if (!first)
    return {};
  return std::make_unique<Interleaved<T>>(n, sign, scale, first);
}
template KernelPtr<float> interleaved_plan(int, int, float);
template KernelPtr<double> interleaved_plan(int, int, double);
// Combine conjugate pairs for an even real transform. Reverse both
// complex order and imaginary signs at the high-frequency boundary.
template <class T>
void avx2_pairs(const T *x, T *out, const T *rot, int m, T scale) {
  using O = Ops<T>;
  constexpr int L = O::lanes;
  auto factor = O::splat(scale);
  int k = 1;
  for (; k + L - 1 <= m / 2; k += L) {
    int high = m - k - L + 1;
    auto p = O::load(x + 2 * k), q = O::mirror(O::load(x + 2 * high));
    auto u = p + q, v = O::rotate(p - q, O::load(rot + 2 * k));
    O::store(out + 2 * k, (u + v) * factor);
    O::store(out + 2 * high, O::mirror((u - v) * factor));
  }
  for (; k <= m / 2; ++k) {
    auto p = Pair<T>::load(x + 2 * k), q = Pair<T>::load(x + 2 * (m - k)).conj();
    auto u = p + q, v = (p - q) * Pair<T>::load(rot + 2 * k);
    ((u + v) * scale).store(out + 2 * k);
    ((u - v).conj() * scale).store(out + 2 * (m - k));
  }
}
template void avx2_pairs(const float *, float *, const float *, int, float);
template void avx2_pairs(const double *, double *, const double *, int, double);
// Apply the chirp or a fixed convolution spectrum, optionally conjugating
// either the input or the result in the same pass.
template <Product mode, class T>
void vector_product(const T *src, const T *tw, T *dst, int n) {
  using O = Ops<T>;
  constexpr int L = O::lanes;
  auto mask = []() {
    if constexpr (std::is_same_v<T, float>)
      return _mm256_setr_ps(0, -0.f, 0, -0.f, 0, -0.f, 0, -0.f);
    else
      return _mm256_setr_pd(0, -0., 0, -0.);
  }();
  auto flip = [&](typename O::V x) {
    if constexpr (std::is_same_v<T, float>)
      return _mm256_xor_ps(x, mask);
    else
      return _mm256_xor_pd(x, mask);
  };
  int j = 0;
  for (; j + L <= n; j += L) {
    auto x = O::load(src + 2 * j);
    if constexpr (mode == Product::conjugate_input)
      x = flip(x);
    auto z = O::rotate(x, O::load(tw + 2 * j));
    if constexpr (mode == Product::conjugate_output)
      z = flip(z);
    O::store(dst + 2 * j, z);
  }
  scalar_product<mode>(src + 2 * j, tw + 2 * j, dst + 2 * j, n - j);
}
template void vector_product<Product::plain>(const double *, const double *,
                                             double *, int);
template void vector_product<Product::plain>(const float *, const float *, float *,
                                             int);
template void vector_product<Product::conjugate_input>(const double *,
                                                       const double *, double *,
                                                       int);
template void vector_product<Product::conjugate_input>(const float *, const float *,
                                                       float *, int);
template void vector_product<Product::conjugate_output>(const double *,
                                                        const double *, double *,
                                                        int);
template void vector_product<Product::conjugate_output>(const float *, const float *,
                                                        float *, int);
} // namespace wtfft
