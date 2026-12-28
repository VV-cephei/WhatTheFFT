#pragma once
#include "../kernel.hpp"
#include <immintrin.h>

// One complex packet holds independent real and imaginary vectors. The
// entries can be neighboring frequency bins or the same bin in several
// transforms. The arithmetic is identical in both layouts.
namespace wtfft::lane {
template <class T> struct Wide;
template <> struct Wide<double> {
  using V = __m256d;
  static V splat(double x) { return _mm256_set1_pd(x); }
  static V madd(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
  static V submul(V a, V b, V c) { return _mm256_fmsub_pd(a, b, c); }
  static V load(const double *p) { return _mm256_loadu_pd(p); }
  static void store(double *p, V x) { _mm256_storeu_pd(p, x); }
  static void transpose(V *x) {
    V a = _mm256_unpacklo_pd(x[0], x[1]), b = _mm256_unpackhi_pd(x[0], x[1]);
    V c = _mm256_unpacklo_pd(x[2], x[3]), d = _mm256_unpackhi_pd(x[2], x[3]);
    x[0] = _mm256_permute2f128_pd(a, c, 0x20);
    x[1] = _mm256_permute2f128_pd(b, d, 0x20);
    x[2] = _mm256_permute2f128_pd(a, c, 0x31);
    x[3] = _mm256_permute2f128_pd(b, d, 0x31);
  }
};
template <> struct Wide<float> {
  using V = __m256;
  static V splat(float x) { return _mm256_set1_ps(x); }
  static V madd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
  static V submul(V a, V b, V c) { return _mm256_fmsub_ps(a, b, c); }
  static V load(const float *p) { return _mm256_loadu_ps(p); }
  static void store(float *p, V x) { _mm256_storeu_ps(p, x); }
  static void transpose(V *x) {
    V a[8], b[8];
    for (int i = 0; i < 8; i += 2) {
      a[i] = _mm256_unpacklo_ps(x[i], x[i + 1]);
      a[i + 1] = _mm256_unpackhi_ps(x[i], x[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
      b[i] = _mm256_shuffle_ps(a[i], a[i + 2], 0x44);
      b[i + 1] = _mm256_shuffle_ps(a[i], a[i + 2], 0xee);
      b[i + 2] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0x44);
      b[i + 3] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0xee);
    }
    for (int i = 0; i < 4; i++) {
      x[i] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x20);
      x[i + 4] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x31);
    }
  }
};

template <class T> struct Complex {
  using V = typename Wide<T>::V;
  V r, i;
  Complex operator+(Complex v) const { return {r + v.r, i + v.i}; }
  Complex operator-(Complex v) const { return {r - v.r, i - v.i}; }
};
template <class T> inline Complex<T> times_scalar(Complex<T> a, T m) {
  auto c = Wide<T>::splat(m);
  return {a.r * c, a.i * c};
}
template <class T> inline Complex<T> add_scaled(Complex<T> a, Complex<T> b, T m) {
  using O = Wide<T>;
  auto u = O::splat(m);
  return {O::madd(b.r, u, a.r), O::madd(b.i, u, a.i)};
}
template <class T> inline Complex<T> rotate(Complex<T> a, Pair<T> w) {
  using O = Wide<T>;
  auto r = O::splat(w.r), i = O::splat(w.i);
  return {O::submul(a.r, r, a.i * i), O::madd(a.r, i, a.i * r)};
}

// Store the first half of each larger odd radix's roots. Frequency j and
// radix - j share the cosine sum and use opposite signs for the sine sum.
template <int R> struct Roots;
template <> struct Roots<7> {
  static constexpr double cosine[] = {1.0, 0.6234898018587335, -0.2225209339563144,
                                      -0.9009688679024191};
  static constexpr double sine[] = {0.0, 0.7818314824680298, 0.9749279121818236,
                                    0.4338837391175581};
};
template <> struct Roots<11> {
  static constexpr double cosine[] = {1.0,
                                      0.8412535328311812,
                                      0.41541501300188644,
                                      -0.14231483827328514,
                                      -0.6548607339452851,
                                      -0.9594929736144974};
  static constexpr double sine[] = {0.0,
                                    0.5406408174555976,
                                    0.9096319953545183,
                                    0.9898214418809327,
                                    0.7557495743542583,
                                    0.28173255684142967};
};
template <> struct Roots<13> {
  static constexpr double cosine[] = {1.0,
                                      0.8854560256532099,
                                      0.5680647467311558,
                                      0.12053668025532305,
                                      -0.3546048870425356,
                                      -0.7485107481711011,
                                      -0.970941817426052};
  static constexpr double sine[] = {0.0,
                                    0.46472317204376856,
                                    0.8229838658936564,
                                    0.992708874098054,
                                    0.9350162426854148,
                                    0.6631226582407952,
                                    0.23931566428755777};
};
template <int R, class T>
inline __attribute__((always_inline)) void dft(Complex<T> *z) {
  using Z = Complex<T>;
  if constexpr (R == 2) {
    auto a = z[0];
    z[0] = a + z[1];
    z[1] = a - z[1];
  } else if constexpr (R == 3) {
    Z a = z[1] + z[2], b = z[1] - z[2];
    Z c = add_scaled<T>(z[0], a, -.5);
    Z d = times_scalar<T>(b, .86602540378443864676);
    z[0] = z[0] + a;
    z[1] = {c.r - d.i, c.i + d.r};
    z[2] = {c.r + d.i, c.i - d.r};
  } else if constexpr (R == 4) {
    Z a = z[0] + z[2], b = z[0] - z[2], c = z[1] + z[3], d = z[1] - z[3];
    z[0] = a + c;
    z[2] = a - c;
    z[1] = {b.r - d.i, b.i + d.r};
    z[3] = {b.r + d.i, b.i - d.r};
  } else if constexpr (R == 6) {
    // The Good-Thomas factorization of six folds three sums and
    // differences into two three-point DFTs. No rotations are needed.
    Z even[3] = {z[0] + z[3], z[2] + z[5], z[4] + z[1]};
    Z odd[3] = {z[0] - z[3], z[2] - z[5], z[4] - z[1]};
    dft<3>(even);
    dft<3>(odd);
    z[0] = even[0];
    z[4] = even[1];
    z[2] = even[2];
    z[3] = odd[0];
    z[1] = odd[1];
    z[5] = odd[2];
  } else if constexpr (R == 8) {
    Z a[] = {z[0], z[2], z[4], z[6]};
    Z b[] = {z[1], z[3], z[5], z[7]};
    dft<4>(a);
    dft<4>(b);
    constexpr T c = T(0.7071067811865475244);
    b[1] = times_scalar<T>({b[1].r - b[1].i, b[1].r + b[1].i}, c);
    b[2] = {-b[2].i, b[2].r};
    b[3] = times_scalar<T>({-b[3].r - b[3].i, b[3].r - b[3].i}, c);
    for (int k = 0; k < 4; k++) {
      z[k] = a[k] + b[k];
      z[k + 4] = a[k] - b[k];
    }
  } else if constexpr (R == 10) {
    // Good-Thomas for 2 x 5. The odd members are five bins away
    // from their even partners. Output k has coordinates k%2, k%5.
    Z a[5], b[5];
    for (int j = 0; j < 5; j++) {
      a[j] = z[2 * j] + z[(2 * j + 5) % 10];
      b[j] = z[2 * j] - z[(2 * j + 5) % 10];
    }
    dft<5>(a);
    dft<5>(b);
    for (int k = 0; k < 10; k++)
      z[k] = k % 2 ? b[k % 5] : a[k % 5];
  } else if constexpr (R == 5) {
    Z a = z[1] + z[4], b = z[2] + z[3], c = z[1] - z[4], d = z[2] - z[3];
    Z f = add_scaled<T>(z[0], a + b, -.25);
    Z g = times_scalar<T>(a - b, .5590169943749474241);
    constexpr double s = .95105651629515357212, t = .58778525229247312917;
    Z u = add_scaled<T>(times_scalar<T>(d, t), c, s),
      v = add_scaled<T>(times_scalar<T>(c, t), d, -s);
    z[0] = z[0] + (a + b);
    Z x = f + g, y = f - g;
    z[1] = {x.r - u.i, x.i + u.r};
    z[4] = {x.r + u.i, x.i - u.r};
    z[2] = {y.r - v.i, y.i + v.r};
    z[3] = {y.r + v.i, y.i - v.r};

  } else {
    static_assert(R == 7 || R == 11 || R == 13);
    constexpr int h = R / 2;
    Z sums[h], diffs[h], dc = z[0];
    for (int k = 0; k < h; k++) {
      sums[k] = z[k + 1] + z[R - 1 - k];
      diffs[k] = z[k + 1] - z[R - 1 - k];
      dc = dc + sums[k];
    }
#pragma GCC unroll 6
    for (int j = 1; j <= h; j++) {
      Z a = z[0], b = {};
#pragma GCC unroll 6
      for (int k = 0; k < h; k++) {
        int f = j * (k + 1) % R;
        int index = f > h ? R - f : f;
        a = add_scaled<T>(a, sums[k], Roots<R>::cosine[index]);
        T sn = Roots<R>::sine[index];
        b = add_scaled<T>(b, diffs[k], f > h ? -sn : sn);
      }
      z[j] = {a.r - b.i, a.i + b.r};
      z[R - j] = {a.r + b.i, a.i - b.r};
    }
    z[0] = dc;
  }
}
} // namespace wtfft::lane
