#include "lanes.hpp"
#include <algorithm>

namespace wtfft {
namespace {
// Four complex samples fit in a pair of 256-bit double vectors or
// 128-bit float vectors. Keep both radix-four stages and the transpose
// in registers, including the real forward and compact inverse layouts.
template <class T> struct Four;
template <> struct Four<double> : lane::Wide<double> {
  static V lo(V a, V b) { return _mm256_unpacklo_pd(a, b); }
  static V hi(V a, V b) { return _mm256_unpackhi_pd(a, b); }
  static V rev(V a) { return _mm256_permute4x64_pd(a, 0x1b); }
  static V clear(V a) { return _mm256_blend_pd(a, V{}, 1); }
  static void put(double *y, V r, V i) {
    store(y, lo(r, i));
    store(y + 4, hi(r, i));
  }
};
template <> struct Four<float> {
  using V = __m128;
  static V rev(V a) { return _mm_shuffle_ps(a, a, 0x1b); }
  static V clear(V a) { return _mm_blend_ps(a, V{}, 1); }
  static V lo(V a, V b) { return _mm_shuffle_ps(a, b, 0x88); }
  static V hi(V a, V b) { return _mm_shuffle_ps(a, b, 0xdd); }
  static V load(const float *x) { return _mm_loadu_ps(x); }
  static V splat(float x) { return _mm_set1_ps(x); }
  static void store(float *y, V a) { _mm_storeu_ps(y, a); }
  static void put(float *y, V r, V i) {
    store(y, _mm_unpacklo_ps(r, i));
    store(y + 4, _mm_unpackhi_ps(r, i));
  }
  static V submul(V a, V b, V c) { return _mm_fmsub_ps(a, b, c); }
  static V madd(V a, V b, V c) { return _mm_fmadd_ps(a, b, c); }
  static void transpose(V *x) { _MM_TRANSPOSE4_PS(x[0], x[1], x[2], x[3]); }
};

template <class T, bool Real, bool Swap, bool Scale>
class Micro16 final : public Kernel<T> {
  using O = Four<T>;
  using V = typename O::V;
  struct Z {
    V r, i;
    Z operator+(Z a) const { return {r + a.r, i + a.i}; }
    Z operator-(Z a) const { return {r - a.r, i - a.i}; }
  };
  static constexpr bool real_input = Real && Swap;
  static constexpr bool real_output = Real && !Swap;
  // An interleaved double load places bins in order 0,2,1,3.
  // The other layouts have natural order.
  static constexpr int order(int i) {
    return sizeof(T) == 8 ? (i % 2) * 2 + i / 2 : i;
  }
  static inline Z dftload(const T *x) {
    auto a = O::load(x), b = O::load(x + 4);
    if constexpr (Swap)
      return {O::hi(a, b), O::lo(a, b)};
    else
      return {O::lo(a, b), O::hi(a, b)};
  }
  static inline void dft4(Z *z) {
    auto e = z[0] + z[2], f = z[0] - z[2], g = z[1] + z[3], h = z[1] - z[3];
    z[0] = e + g;
    z[2] = e - g;
    z[1] = {f.r - h.i, f.i + h.r};
    z[3] = {f.r + h.i, f.i - h.r};
  }
  static inline void trans(Z *z) {
    V r[4], i[4];
    for (int j = 0; j < 4; j++) {
      auto v = z[real_output ? j : order(j)];
      r[j] = v.r;
      i[j] = v.i;
    }
    O::transpose(r);
    O::transpose(i);
    for (int j = 0; j < 4; j++)
      z[real_input ? j : order(j)] = {r[j], i[j]};
  }
  static inline Z times(Z a, Z b) {
    return {O::submul(a.r, b.r, a.i * b.i), O::madd(a.r, b.i, a.i * b.r)};
  }
  void emit(T *y, Z z) const {
    if constexpr (Scale) {
      z.r *= O::splat(factor);
      z.i *= O::splat(factor);
    }
    if constexpr (Swap)
      std::swap(z.r, z.i);
    O::put(y, z.r, z.i);
  }
  Z w[3];
  T factor;

public:
  explicit Micro16(T scale) : factor(scale) {
    for (int p = 1; p < 4; p++) {
      T r[4], i[4];
      for (int j = 0; j < 4; j++) {
        auto z = Pair<T>::root(p * (real_input ? j : order(j)), 16);
        r[j] = z.r;
        i[j] = z.i;
      }
      w[p - 1] = {O::load(r), O::load(i)};
    }
  }
  void run(const T *x, T *y) override {
    Z z[4];
    if constexpr (real_output) {
      // Restore only bins 9 through 15 by symmetry. DC and Nyquist
      // ignore the caller's imaginary values, even when nonfinite.
      z[0] = dftload(x);
      z[0].i = O::clear(z[0].i);
      z[1] = dftload(x + 8);
      auto c = dftload(x + 10), d = dftload(x + 2);
      z[2] = {O::rev(c.r), O::clear(-O::rev(c.i))};
      z[3] = {O::rev(d.r), -O::rev(d.i)};
      dft4(z);
    } else if constexpr (Real) {
      // Swapping real and imaginary on both sides of the positive
      // DFT gives the negative sign. A real row starts as purely imaginary.
      V a = O::load(x), b = O::load(x + 4), c = O::load(x + 8), d = O::load(x + 12);
      V e = a + c, f = a - c, g = b + d, h = b - d;
      z[0] = {V{}, e + g};
      z[1] = {-h, f};
      z[2] = {V{}, e - g};
      z[3] = {h, f};
    } else {
      for (int p = 0; p < 4; p++)
        z[p] = dftload(x + 8 * p);
      dft4(z);
    }
    for (int p = 1; p < 4; p++)
      z[p] = times(z[p], w[p - 1]);
    trans(z);
    dft4(z);
    if constexpr (real_output) {
      for (int j = 0; j < 4; j++) {
        auto v = z[j].r;
        if constexpr (Scale)
          v *= O::splat(factor);
        O::store(y + 4 * j, v);
      }
      return;
    }
    emit(y, z[0]);
    emit(y + 8, z[1]);
    if constexpr (Real) {
      y[1] = 0;
      y[16] = z[2].i[0] * (Scale ? factor : T(1));
      y[17] = 0;
    } else {
      emit(y + 16, z[2]);
      emit(y + 24, z[3]);
    }
  }
  const char *name() const noexcept override { return "avx2-16"; }
};
template <bool Real, bool Swap, class T> KernelPtr<T> make(T scale) {
  if (scale == T(1))
    return std::make_unique<Micro16<T, Real, Swap, false>>(scale);
  return std::make_unique<Micro16<T, Real, Swap, true>>(scale);
}
} // namespace
template <class T> KernelPtr<T> sixteen_plan(int sign, T scale, bool real) {
  if (real)
    return sign < 0 ? make<true, true>(scale) : make<true, false>(scale);
  return sign < 0 ? make<false, true>(scale) : make<false, false>(scale);
}
template KernelPtr<double> sixteen_plan(int, double, bool);
template KernelPtr<float> sixteen_plan(int, float, bool);
} // namespace wtfft
