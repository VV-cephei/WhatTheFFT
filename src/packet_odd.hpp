#pragma once
#include "kernel.hpp"
#include "packet_ops.hpp"
#include <algorithm>
#include <vector>

namespace wtfft::packet {
// Keep a double-precision coefficient table below 48 KiB.
inline constexpr int odd_limit = 109;
// A short odd transform, vectorized over pairs of reflected frequencies.
// The first and last partial packets overlap. Never load past an input row.
template <class T> struct Odd final : Kernel<T> {
  using O = Ops<T>;
  static constexpr int L = O::L;
  using V = typename O::V;
  struct Z {
    V r, i;
  };
  static constexpr int limit = odd_limit;
  std::vector<Z> weights;
  int n;
  bool real, inv;
  T scale;
  Odd(int size, int sign, T factor, bool compact)
      : n(size), real(compact), inv(sign > 0), scale(factor) {
    int h = n / 2;
    weights.reserve(h * ((h + L - 1) / L));
    for (int t = 0; t < h; t += L) {
      int i = std::min(t, h - L);
      for (int j = 1; j <= h; j++) {
        Z a;
        for (int k = 0; k < L; k++) {
          auto p = Pair<T>::root(sign * (i + k + 1) * j, n);
          a.r[k] = p.r;
          a.i[k] = p.i;
        }
        weights.push_back(a);
      }
    }
  }
  static V reverse(V a) {
    if constexpr (L == 2)
      return V{a[1], a[0]};
    else
      return V{a[3], a[2], a[1], a[0]};
  }
  template <bool Real, bool Inverse = false>
  void apply(const T *x, T *y, int sx = 1, int sy = 1) const {
    int h = n / 2;
    T a[limit / 2], b[limit / 2], c[limit / 2], d[limit / 2];
    T r = x[0], i = Real ? T(0) : x[1], dc = r, dc_i = i;
    for (int j = 0; j < h; j++) {
      int u = (j + 1) * sx, v = (n - 1 - j) * sx;
      if constexpr (Real && Inverse) {
        a[j] = T(2) * x[2 * u];
        b[j] = T(2) * x[2 * u + 1];
      } else if constexpr (Real) {
        a[j] = x[u] + x[v];
        b[j] = x[u] - x[v];
      } else {
        a[j] = x[2 * u] + x[2 * v];
        b[j] = x[2 * u] - x[2 * v];
        c[j] = x[2 * u + 1] + x[2 * v + 1];
        d[j] = x[2 * u + 1] - x[2 * v + 1];
        dc_i += c[j];
      }
      dc += a[j];
    }
    y[0] = dc * scale;
    if constexpr (!Real || !Inverse)
      y[1] = dc_i * scale;
    auto q = weights.data();
    for (int p = 0; p < h; p += L) {
      int t = 1 + std::min(p, h - L);
      V e = O::splat(r), f{}, g = O::splat(i), k{};
      for (int j = 0; j < h; j++) {
        Z w = q[j];
        e += a[j] * w.r;
        f += b[j] * w.i;
        if constexpr (!Real) {
          g += c[j] * w.r;
          k += d[j] * w.i;
        }
      }
      q += h;
      if constexpr (Real && Inverse) {
        auto u = (e - f) * scale, v = (e + f) * scale;
        if (sy == 1) {
          O::store(y + t, u);
          O::store(y + n - t - L + 1, reverse(v));
        } else
          for (int j = 0; j < L; j++) {
            y[(t + j) * sy] = u[j];
            y[(n - t - j) * sy] = v[j];
          }
      } else if constexpr (Real)
        O::join(y + 2 * t, e * scale, f * scale);
      else {
        O::join(y + 2 * t, (e - k) * scale, (g + f) * scale);
        O::join(y + 2 * (n - t - L + 1), reverse((e + k) * scale),
                reverse((g - f) * scale));
      }
    }
  }
  void run(const T *x, T *y) override {
    if (!real)
      apply<false>(x, y);
    else if (inv)
      apply<true, true>(x, y);
    else
      apply<true, false>(x, y);
  }
  const char *name() const noexcept override { return "simd128-odd"; }
};
} // namespace wtfft::packet
