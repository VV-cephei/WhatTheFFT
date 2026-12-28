#include "lanes.hpp"
#include <algorithm>
#include <vector>
namespace wtfft {
namespace {
template <class T> class GroupedReal final : public RowGroup<T> {
  using O = lane::Wide<T>;
  using V = typename O::V;
  using Z = lane::Complex<T>;
  static constexpr int L = sizeof(V) / sizeof(T);
  struct Unit {
    V x;
  };
  // Two real work buffers. Reserve the endpoints for compact DC and
  // Nyquist values and keep untouched pages cold on single-row plans.
  std::unique_ptr<Unit[]> tmp;
  struct Pass {
    int w, r;
    std::vector<Pair<T>> tw;
    Pass(int width, int radix) : w(width), r(radix) {
      int end = w / 2 + 1;
      tw.reserve(end * (r - 1));
      for (int i = 0; i < end; i++)
        for (int j = 1; j < r; j++)
          tw.push_back(Pair<T>::root(i * j, w * r));
    }
  };
  int n;
  bool back;
  T scale;
  std::vector<Pass> passes;

public:
  GroupedReal(int size, int sign, T factor)
      : tmp(new Unit[2 * size + 8]), n(size), back(sign > 0), scale(factor) {
    int w = 1;
    // Complete odd radices before introducing a Nyquist boundary.
    for (int r : {3, 5, 7, 11, 13, 4, 2})
      while ((n / w) % r == 0) {
        passes.emplace_back(w, r);
        w *= r;
      }
  }

private:
  // Transpose L rows into SIMD lanes. Row j stays in its own lane even
  // when another row contains extreme magnitudes or nonfinite values.
  static inline void gather(const T *x, size_t stride, Unit *dst, int length) {
    int j = 0;
    for (; j + L <= length; j += L) {
      V rows[L];
      for (int i = 0; i < L; i++)
        rows[i] = O::load(x + i * stride + j);
      O::transpose(rows);
      for (int i = 0; i < L; i++)
        dst[i + j].x = rows[i];
    }
    for (; j < length; j++) {
      T values[L];
      for (int i = 0; i < L; i++)
        values[i] = x[i * stride + j];
      dst[j].x = O::load(values);
    }
  }
  template <bool Scale, bool Conj>
  void scatter(const Unit *src, T *y, size_t stride, int length) const {
    int j = 0;
    for (; j + L <= length; j += L) {
      V rows[L];
      for (int i = 0; i < L; i++) {
        V x = src[i + j].x;
        if constexpr (Scale)
          x *= O::splat(scale);
        if constexpr (Conj)
          if (i & 1)
            x = -x;
        rows[i] = x;
      }
      O::transpose(rows);
      for (int i = 0; i < L; i++)
        O::store(y + i * stride + j, rows[i]);
    }
    for (; j < length; j++) {
      T values[L];
      V x = src[j].x;
      if constexpr (Scale)
        x *= O::splat(scale);
      if constexpr (Conj)
        if (j & 1)
          x = -x;
      O::store(values, x);
      for (int i = 0; i < L; i++)
        y[i * stride + j] = values[i];
    }
  }
  // Each intermediate length w occupies exactly w scalar vectors:
  // DC, interleaved positive bins, then the real Nyquist value for even w.
  // Negative frequencies are implicit conjugates of their partners.
  static inline Z packed(const Unit *x, int bins, int k) {
    if (k == 0)
      return {x[0].x, V{}};
    if (2 * k == bins)
      return {x[bins - 1].x, V{}};
    if (k > bins / 2)
      return {x[2 * (bins - k) - 1].x, -x[2 * (bins - k)].x};
    return {x[2 * k - 1].x, x[2 * k].x};
  }
  static inline void pack(Unit *x, int bins, int k, Z v) {
    if (k == 0) {
      x[0].x = v.r;
      return;
    }
    if (2 * k == bins) {
      x[bins - 1].x = v.r;
      return;
    }
    x[2 * k - 1].x = v.r;
    x[2 * k].x = v.i;
  }
  // k = 0, and k = w/2 for even w, have real subtransform inputs.
  // Handle both boundaries without loading a nonexistent imaginary part.
  template <int R, bool Inverse, bool Zero>
  static inline void boundary(int w, int stride, int j, int k, const Unit *src,
                              Unit *dst, const Pair<T> *weights) {
    Z z[R];
    for (int l = 0; l < R; l++) {
      if constexpr (Inverse) {
        z[l] = packed(src + j * R, R * w, k + l * w);
      } else {
        auto a = Z{src[l * stride + j + (Zero ? 0 : w - 1)].x, V{}};
        if (l && !Zero)
          a = lane::rotate(a, weights[l - 1]);
        z[l] = a;
      }
    }
    lane::dft<R>(z);
    if constexpr (Inverse) {
      for (int l = 0; l < R; l++) {
        auto a = z[l];
        if (l && !Zero)
          a = lane::rotate(a, weights[l - 1]);
        dst[l * stride + j + (Zero ? 0 : w - 1)].x = a.r;
      }
    } else {
      for (int l = 0; l <= (Zero ? R / 2 : (R - 1) / 2); l++)
        pack(dst + j * R, w * R, k + l * w, z[l]);
    }
  }
  // At interior k, each of the R outputs is either a stored bin k+l*w
  // or the conjugate of bin (R-l)*w-k. The inverse traverses the same
  // stages in reverse, reading those partners instead of writing them.
  template <int R, bool Inverse>
  void real_pass(const Pass &p, const Unit *__restrict x, Unit *__restrict y) const {
    const int w = p.w, stride = n / R;
    for (int j = 0; j < stride; j += w) {
      auto weights = p.tw.data();
      boundary<R, Inverse, true>(w, stride, j, 0, x, y, weights);
      for (int k = 1; k <= (w - 1) / 2; k++) {
        weights += R - 1;
        Z z[R];
        for (int l = 0; l < R; l++) {
          if constexpr (Inverse) {
            int f = l <= (R - 1) / 2 ? k + l * w : (R - l) * w - k;
            Z a{x[j * R + 2 * f - 1].x, x[j * R + 2 * f].x};
            if (l > (R - 1) / 2)
              a.i = -a.i;
            z[l] = a;
          } else {
            int f = j + l * stride + 2 * k;
            Z a{x[f - 1].x, x[f].x};
            if (l)
              a = lane::rotate(a, weights[l - 1]);
            z[l] = a;
          }
        }
        lane::dft<R>(z);
        for (int l = 0; l < R; l++) {
          if constexpr (Inverse) {
            Z a = z[l];
            if (l)
              a = lane::rotate(a, weights[l - 1]);
            int f = j + l * stride + 2 * k;
            y[f - 1].x = a.r;
            y[f].x = a.i;
          } else {
            int f = l <= (R - 1) / 2 ? k + l * w : (R - l) * w - k;
            y[j * R + 2 * f - 1].x = z[l].r;
            y[j * R + 2 * f].x = l > (R - 1) / 2 ? -z[l].i : z[l].i;
          }
        }
      }
      if (!(w & 1))
        boundary<R, Inverse, false>(w, stride, j, w / 2, x, y, weights + (R - 1));
    }
  }

  template <bool Inverse> void apply(const T *x, T *y, size_t a, size_t b) {
    Unit *u = tmp.get() + 1, *v = u + n + 4;
    if constexpr (Inverse) {
      // Read DC and all frequency pairs. The unused imaginary part of an
      // even Nyquist bin is outside these n+1 scalars.
      gather(x, a, u - 1, n + 1);
      u[0] = u[-1];
    } else
      gather(x, a, u, n);
    for (size_t j = 0; j < passes.size(); j++) {
      const auto &p = passes[Inverse ? passes.size() - 1 - j : j];
      switch (p.r) {
      case 2:
        real_pass<2, Inverse>(p, u, v);
        break;
      case 3:
        real_pass<3, Inverse>(p, u, v);
        break;
      case 4:
        real_pass<4, Inverse>(p, u, v);
        break;
      case 5:
        real_pass<5, Inverse>(p, u, v);
        break;
      case 7:
        real_pass<7, Inverse>(p, u, v);
        break;
      case 11:
        real_pass<11, Inverse>(p, u, v);
        break;
      case 13:
        real_pass<13, Inverse>(p, u, v);
        break;
      }
      std::swap(u, v);
    }
    int length = n;
    // Both directions use positive rotations. Conjugating a positive-sign
    // transform of real input gives the requested negative exponent.
    if constexpr (!Inverse) {
      u[-1] = u[0];
      u[0].x = V{};
      u[n].x = V{};
      --u;
      length = 2 * (n / 2 + 1);
    }
    if (scale == T(1))
      scatter<false, !Inverse>(u, y, b, length);
    else
      scatter<true, !Inverse>(u, y, b, length);
  }

public:
  size_t run(const T *x, T *y, size_t a, size_t b, size_t count) override {
    size_t i = 0;
    for (; i + L <= count; i += L) {
      if (back)
        apply<true>(x + i * a, y + i * b, a, b);
      else
        apply<false>(x + i * a, y + i * b, a, b);
    }
    return i;
  }
};
} // namespace
template <class T>
std::unique_ptr<RowGroup<T>> group_plan(int n, int sign, T factor) {
  // With a whole number of complex vectors per half transform it is
  // usually faster to keep the existing packed kernel. Bound the two
  // scratch buffers to about 1 MiB combined.
  constexpr int lanes = 32 / sizeof(T);
  if (n < 8 || n > 16384 || n % (2 * lanes) == 0 || residual(n) != 1)
    return {};
  return std::make_unique<GroupedReal<T>>(n, sign, factor);
}
template std::unique_ptr<RowGroup<double>> group_plan(int, int, double);
template std::unique_ptr<RowGroup<float>> group_plan(int, int, float);
} // namespace wtfft
