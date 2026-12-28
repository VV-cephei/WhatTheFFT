#include "columns.hpp"

namespace wtfft {
namespace {
// Decimation in frequency with an odd radix R, n=R*m.
// The first real butterfly produces one real sequence of length m
// and (R-1)/2 independent complex sequences. After rotation, FFT k
// contributes bins k+R*j and their conjugates at (R-k)+R*(m-1-j).
// This avoids materializing a full complex transform of a real row.
template <class T, int R> class Decimation final : public Kernel<T> {
  using P = Pair<T>;
  using U = columns::Tile<T>;
  using O = typename U::O;
  using Z = typename U::Z;
  using V = typename U::V;
  static constexpr int L = U::L, H = R / 2;
  int m, stride;
  bool inverse;
  T scale;
  KernelPtr<T> zero, inner;
  std::vector<T> data;
  std::vector<Z> tw;
  // Convert between the natural real order and the interleaved
  // complex packet order. This permutation is its own inverse.
  static V perm(V z) {
    if constexpr (L == 4)
      return _mm256_permute4x64_pd(z, 0xd8);
    else
      return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(z), 0xd8));
  }
  T *row(int k) { return data.data() + stride + 2 * m * (k - 1); }
  template <bool Inverse> void digit(const T *x, T *y) {
    const Z *w = tw.data();
    for (int j = 0; j < m; j += L) {
      int i = std::min(j, m - L);
      Z z[R];
      if constexpr (Inverse) {
        z[0] = {perm(O::load(data.data() + i)), V{}};
        for (int k = 1; k <= H; k++) {
          auto a = U::mul(U::load(row(k) + 2 * i), w[k - 1]);
          z[k] = a;
          z[R - k] = {a.r, -a.i};
        }
      } else {
        for (int k = 0; k < R; k++)
          z[k] = {perm(O::load(x + k * m + i)), V{}};
      }
      lane::dft<R>(z);
      if constexpr (Inverse) {
        for (int k = 0; k < R; k++)
          O::store(y + k * m + i, perm(z[k].r) * O::splat(scale));
      } else {
        O::store(data.data() + i, perm(z[0].r));
        for (int k = 1; k <= H; k++)
          U::store(row(k) + 2 * i, U::mul(z[k], w[k - 1]));
      }
      w += H;
    }
  }
  // Both complex stages use the positive exponent. Conjugate the
  // directly stored forward bins, leaving their mirrors unchanged.
  void forward(const T *x, T *y) {
    digit<false>(x, nullptr);
    zero->run(data.data(), data.data());
    for (int k = 1; k <= H; k++)
      inner->run(row(k), row(k));
    for (int j = 0; j < m / 2; j++) {
      T *p = y + 2 * j * R;
      (P::load(data.data() + 2 * j) * scale).store(p);
      for (int k = 1; k <= H; k++) {
        (P::load(row(k) + 2 * j).conj() * scale).store(p + 2 * k);
        (P::load(row(k) + 2 * (m - 1 - j)) * scale).store(p + 2 * (R - k));
      }
    }
    int edge = m / 2;
    (P::load(data.data() + 2 * edge) * scale).store(y + 2 * edge * R);
    if (m & 1)
      for (int k = 1; k <= H; k++)
        (P::load(row(k) + 2 * edge).conj() * scale).store(y + 2 * (edge * R + k));
  }
  void backward(const T *x, T *y) {
    for (int j = 0; j <= m / 2; j++)
      P::load(x + 2 * j * R).store(data.data() + 2 * j);
    zero->run(data.data(), data.data());
    for (int k = 1; k <= H; k++) {
      T *p = row(k);
      for (int j = 0; j < m / 2; j++) {
        P::load(x + 2 * (j * R + k)).store(p + 2 * j);
        P::load(x + 2 * (j * R + R - k)).conj().store(p + 2 * (m - 1 - j));
      }
      if (m & 1)
        P::load(x + 2 * ((m / 2) * R + k)).store(p + 2 * (m / 2));
      inner->run(p, p);
    }
    digit<true>(nullptr, y);
  }

public:
  Decimation(int n, int sign, T scale)
      : m(n / R), stride(2 * (m / 2 + 1)), inverse(sign > 0), scale(scale),
        zero(real_plan<T>(m, sign, T(1))), inner(complex_plan<T>(m, 1, T(1))),
        data(stride + 2 * m * H) {
    for (int j = 0; j < m; j += L) {
      int i = std::min(j, m - L);
      for (int k = 1; k <= H; k++) {
        T v[2 * L];
        for (int t = 0; t < L; t++)
          P::root((i + t) * k, n).store(v + 2 * t);
        tw.push_back(U::load(v));
      }
    }
  }
  void run(const T *x, T *y) override {
    if (inverse)
      backward(x, y);
    else
      forward(x, y);
  }
  const char *name() const noexcept override { return "avx2-dif-real"; }
};
} // namespace
template <class T> KernelPtr<T> decimation_plan(int n, int sign, T scale) {
  // Odd rows otherwise require a full complex work array. A double
  // length divisible by four only once also benefits from preserving
  // four-bin packets through the remaining complex transform.
  if (!(n & 1) && (sizeof(T) == 4 || n % 8 != 4 || n < 1024 || n % 11 == 0 ||
                   n % 13 == 0 || residual(n) != 1))
    return {};
  // Keep the inner transform large enough for a full SIMD pass.
  constexpr int minimum = sizeof(T) == 4 ? 64 : 24;
  if (n % 7 == 0 && n / 7 >= minimum)
    return std::make_unique<Decimation<T, 7>>(n, sign, scale);
  if (n % 5 == 0 && n / 5 >= minimum)
    return std::make_unique<Decimation<T, 5>>(n, sign, scale);
  if (n % 3 == 0 && n / 3 >= minimum)
    return std::make_unique<Decimation<T, 3>>(n, sign, scale);
  if (n % 11 == 0 && n / 11 >= minimum)
    return std::make_unique<Decimation<T, 11>>(n, sign, scale);
  if (n % 13 == 0 && n / 13 >= minimum)
    return std::make_unique<Decimation<T, 13>>(n, sign, scale);
  return {};
}
template KernelPtr<float> decimation_plan(int, int, float);
template KernelPtr<double> decimation_plan(int, int, double);
} // namespace wtfft
