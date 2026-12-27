#pragma once
#include "fft.hpp"
namespace wtfft::simd {
inline std::vector<int> schedule(int n) {
  if (n < 16 || (n & (n - 1)) || n > (1 << 24))
    throw std::invalid_argument("expected power of two from 16 to 2^24");
  switch (n) {
  case 16:
    return {4, 4};
  case 32:
    return {8, 4};
  case 64:
    return {4, 4, 4};
  case 128:
    return {4, 4, 8};
  case 256:
    return {4, 8, 8};
  case 512:
    return {4, 4, 4, 8};
  case 1024:
    return {4, 8, 4, 8};
  case 2048:
    return {4, 4, 4, 4, 8};
  case 8192:
    return {4, 4, 4, 4, 4, 8};
  case 32768:
    return {4, 4, 4, 4, 4, 4, 8};
  case 131072:
    return {4, 4, 4, 4, 4, 4, 4, 8};
  }
  std::vector<int> path;
  while (n > 8) {
    path.push_back(4);
    n /= 4;
  }
  if (n == 8)
    path.push_back(2);
  path.push_back(4);
  return path;
}
struct Direct : Plan {
  explicit Direct(int n) : Plan(n, schedule(n)) {}

  template <int N, int W, int R, int... Rest>
  inline __attribute__((always_inline)) void next(Z *src, Z *dst, double *out,
                                                  const Weight *w) {
    if constexpr (sizeof...(Rest) == 0) {
      static_assert(N == 4 * W * R);
      finish<R, N>(src, out);
    } else {
      pass<R, N>(src, dst, W, w);
      next<N, W * R, Rest...>(dst, src, out, w + (R - 1) * (N / (4 * R * W)));
    }
  }
  template <int N, int R, int... Rest>
  inline __attribute__((always_inline)) void fixed(const double *in, double *out) {
    start<R, N>(in, tmp.data());
    next<N, R / 4, Rest...>(tmp.data(), alt.data(), out, tw.data());
  }
  void execute(const double *in, double *out) {
    switch (n) {
    case 16:
      return fixed<16, 4, 4>(in, out);
    case 32:
      return fixed<32, 8, 4>(in, out);
    case 64:
      return fixed<64, 4, 4, 4>(in, out);
    case 128:
      return fixed<128, 4, 4, 8>(in, out);
    case 256:
      return fixed<256, 4, 8, 8>(in, out);
    case 512:
      return fixed<512, 4, 4, 4, 8>(in, out);
    case 1024:
      return fixed<1024, 4, 8, 4, 8>(in, out);
    case 2048:
      return fixed<2048, 4, 4, 4, 4, 8>(in, out);
    case 4096:
      return fixed<4096, 4, 4, 4, 4, 4, 4>(in, out);
    case 8192:
      return fixed<8192, 4, 4, 4, 4, 4, 8>(in, out);
    case 16384:
      return fixed<16384, 4, 4, 4, 4, 4, 4, 4>(in, out);
    case 32768:
      return fixed<32768, 4, 4, 4, 4, 4, 4, 8>(in, out);
    case 65536:
      return fixed<65536, 4, 4, 4, 4, 4, 4, 4, 4>(in, out);
    case 131072:
      return fixed<131072, 4, 4, 4, 4, 4, 4, 4, 8>(in, out);
    default:
      return Plan::execute(in, out);
    }
  }
};
} // namespace wtfft::simd
#include <memory>
namespace wtfft::simd {
struct Matrix {
  int n, a, b, pitch;
  Direct col, row;
  std::vector<double> mid, buf, res;
  std::vector<Z> tw;
  static constexpr int group = 32;
  Matrix(int length, int h)
      : n(length), a(h), b(n / a), pitch(b + 4), col(a), row(b), mid(2 * a * pitch),
        buf(8 * std::max(a, b)), res(buf.size()),
        tw((group + (b + group - 1) / group) * a / 4) {
    for (int j = 0; j < group + (b + group - 1) / group; j++)
      for (int i = 0; i < a; i += 4) {
        double d[8];
        for (int s = 0; s < 4; s++) {
          auto w = root((i + s) * (j < group ? j : (j - group) * group), n);
          d[2 * s] = w.c;
          d[2 * s + 1] = w.s;
        }
        tw[(j * a + i) / 4] = load(d);
      }
  }
  // Transpose four complex elements from each of four rows.
  template <bool Stream = false>
  static inline void tile(const double *src, int s, double *dst, int d) {
    auto put = [](double *p, V z) {
      if constexpr (Stream)
        _mm256_stream_pd(p, z);
      else
        _mm256_storeu_pd(p, z);
    };
    for (int x = 0; x < 4; x += 2) {
      V v = _mm256_loadu_pd(src + 2 * x), w = _mm256_loadu_pd(src + 2 * x + s);
      V y = _mm256_loadu_pd(src + 2 * x + 2 * s),
        z = _mm256_loadu_pd(src + 2 * x + 3 * s);
      put(dst + x * d, _mm256_permute2f128_pd(v, w, 0x20));
      put(dst + x * d + 4, _mm256_permute2f128_pd(y, z, 0x20));
      put(dst + (x + 1) * d, _mm256_permute2f128_pd(v, w, 0x31));
      put(dst + (x + 1) * d + 4, _mm256_permute2f128_pd(y, z, 0x31));
    }
  }
  void execute(const double *src, double *dst) {
    double *x = buf.data(), *y = res.data(), *m = mid.data();
    for (int j = 0; j < b; j += 4) {
      for (int i = 0; i < a; i += 4) {
        if (i + 16 < a)
          for (int k = 0; k < 4; k++)
            _mm_prefetch((const char *)(src + 2 * ((i + k + 16) * b + j)),
                         _MM_HINT_T0);
        tile(src + 2 * (i * b + j), 2 * b, x + 2 * i, 2 * a);
      }
      for (int k = 0; k < 4; k++) {
        col.execute(x + 2 * a * k, y + 2 * a * k);
        for (int i = 0; i < a; i += 4) {
          double *p = y + 2 * (a * k + i);
          auto factor = times(tw[(((j + k) % group) * a + i) / 4],
                              tw[((group + (j + k) / group) * a + i) / 4]);
          store(p, times(load(p), factor));
        }
      }
      for (int i = 0; i < a; i += 4)
        tile(y + 2 * i, 2 * a, m + 2 * (i * pitch + j), 2 * pitch);
    }
    for (int i = 0; i < a; i += 4) {
      for (int k = 0; k < 4; k++)
        row.execute(m + 2 * pitch * (i + k), y + 2 * b * k);
      for (int j = 0; j < b; j += 4)
        tile(y + 2 * j, 2 * b, dst + 2 * (j * a + i), 2 * a);
    }
  }
};
} // namespace wtfft::simd
