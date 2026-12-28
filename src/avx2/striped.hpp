#pragma once
#include "matrix.hpp"
#include <array>
#include <cstdint>
namespace wtfft::simd {
// SIMD lanes follow four adjacent columns through every column stage.
// This eliminates both 4x4 transposes from the first phase.
template <int... Stages> struct Striped {
  static constexpr int A = (Stages * ...);
  static constexpr std::array<int, sizeof...(Stages)> radices{Stages...};
  static_assert(((Stages == 2 || Stages == 4 || Stages == 8) && ...));
  int n, b, pitch, rows;
  Direct row;
  std::vector<Z> tmp, alt;
  std::vector<double> mid, buf;
  std::vector<Weight> w, coarse;
  std::vector<Z> fine;
  static constexpr int group = 32;
  static constexpr int real_rows = 8;
  explicit Striped(int length, bool real = false)
      : n(length), b(n / A), pitch(b + 4), rows(real        ? 2 * real_rows
                                                : b == 2048 ? 64
                                                            : 16),
        row(b), tmp(A), alt(A), mid(2 * A * pitch + 8),
        buf(2 * (rows + (real ? 1 : 0)) * pitch + 8) {
    static_assert(A == 128 || A == 256 || A == 512 || A == 1024);
    if (A * b != n || b % group)
      throw std::invalid_argument("matrix length");
    int m = A;
    for (int r : radices) {
      if (m == r)
        break;
      for (int j = 0; j < m / r; ++j)
        for (int k = 1; k < r; ++k)
          w.push_back(root(j * k, m));
      m /= r;
    }
    for (int j = 0; j < group; j += 4)
      for (int i = 0; i < A; ++i) {
        double d[8];
        for (int k = 0; k < 4; ++k) {
          auto z = root(i * (j + k), n);
          d[2 * k] = z.c;
          d[2 * k + 1] = z.s;
        }
        fine.push_back(load(d));
      }
    for (int j = group; j < b; j += group)
      for (int i = 0; i < A; ++i)
        coarse.push_back(root(i * j, n));
  }
  static inline Z broadcast(Weight z) {
    return {_mm256_set1_pd(z.c), _mm256_set1_pd(z.s)};
  }
  template <int W, int I>
  inline void stage(Z *src, Z *dst, const Weight *weight, double *m, const Z *lo,
                    const Weight *hi) {
    constexpr int R = radices[I];
    if constexpr (W * R == A) {
      for (int t = 0; t < W; ++t) {
        Z z[R];
        for (int q = 0; q < R; ++q)
          z[q] = src[q * W + t];
        butterfly<R>(z);
        for (int q = 0; q < R; ++q) {
          int i = t + q * W;
          Z v = lo[i];
          if (hi)
            v = times(v, broadcast(hi[i]));
          store(m + 2 * i * pitch, times(z[q], v));
        }
      }
    } else {
      constexpr int stride = A / R;
      for (int j = 0; j < stride; j += W) {
        for (int t = 0; t < W; ++t) {
          Z z[R];
          for (int q = 0; q < R; ++q)
            z[q] = src[q * stride + j + t];
          butterfly<R>(z);
          dst[R * j + t] = z[0];
          for (int q = 1; q < R; ++q)
            dst[R * j + q * W + t] =
                j ? times(z[q], broadcast(weight[q - 1])) : z[q];
        }
        weight += R - 1;
      }
      stage<W * R, I + 1>(dst, src, weight, m, lo, hi);
    }
  }
  // Each buffer has eight spare doubles. Pad successive rows by one cache
  // line so loads from the same column land in different L1 cache sets.
  static double *aligned(std::vector<double> &v) {
    auto offset = reinterpret_cast<std::uintptr_t>(v.data()) % 64;
    return v.data() + ((64 - offset) % 64) / sizeof(double);
  }
  template <bool Swap> void columns(const double *x, double *m) {
    for (int j = 0; j < b; j += 4) {
      constexpr int R = radices[0];
      auto weight = w.data();
      for (int i = 0; i < A / R; ++i) {
        Z z[R];
        for (int q = 0; q < R; ++q)
          z[q] = exchange<Swap>(load(x + 2 * ((i + q * (A / R)) * b + j)));
        butterfly<R>(z);
        tmp[R * i] = z[0];
        for (int q = 1; q < R; ++q)
          tmp[R * i + q] = i ? times(z[q], broadcast(weight[q - 1])) : z[q];
        weight += R - 1;
      }
      stage<R, 1>(tmp.data(), alt.data(), weight, m + 2 * j,
                  fine.data() + (j % group) / 4 * A,
                  j < group ? nullptr : coarse.data() + (j / group - 1) * A);
    }
  }
  template <bool Stream> void finish(const double *m, double *scratch, double *out) {
    for (int i = 0; i < A; i += rows) {
      for (int k = 0; k < rows; ++k)
        row.execute(m + 2 * pitch * (i + k), scratch + 2 * pitch * k);
      for (int j = 0; j < b; j += 4)
        for (int k = 0; k < rows; k += 4)
          Matrix::tile<Stream>(scratch + 2 * (k * pitch + j), 2 * pitch,
                               out + 2 * (j * A + i + k), 2 * A);
    }
    if constexpr (Stream)
      _mm_sfence();
  }
  void execute(const double *x, double *out) {
    auto m = aligned(mid), scratch = aligned(buf);
    if (row.swap_output)
      columns<true>(x, m);
    else
      columns<false>(x, m);
    // All output rows have the same alignment. Unaligned buffers are legal.
    if (reinterpret_cast<std::uintptr_t>(out) % 32 == 0)
      finish<true>(m, scratch, out);
    else
      finish<false>(m, scratch, out);
  }
};
} // namespace wtfft::simd
