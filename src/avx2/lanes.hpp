#pragma once
#include "../simd/lanes.hpp"
#include <immintrin.h>
namespace wtfft::lane {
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

} // namespace wtfft::lane
