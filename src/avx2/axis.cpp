#include "columns.hpp"
namespace wtfft {
namespace {
// For a non-trailing axis each packet can load adjacent columns
// directly. Keep the columns in separate lanes throughout the FFT.
template <class T> struct AxisGroup final : RowGroup<T> {
  using Layout = columns::Tile<T>;
  using Z = typename Layout::Z;
  static constexpr int L = Layout::L;
  columns::Column<T> fft;
  bool reverse;
  AxisGroup(int n, int sign) : fft(n), reverse(sign < 0) {}
  template <bool Swap> void apply(const T *x, T *y, size_t sx, size_t sy) {
    auto a = fft.first.get();
    for (int i = 0; i < fft.n; i++) {
      auto z = Layout::load(x + sx * i);
      a[i] = Swap ? Layout::exchange(z) : z;
    }
    auto b = fft.apply(a);
    for (int i = 0; i < fft.n; i++)
      Layout::store(y + sy * i, Swap ? Layout::exchange(b[i]) : b[i]);
  }
  size_t run(const T *x, T *y, size_t sx, size_t sy, size_t count) override {
    size_t j = 0;
    for (; j + L <= count; j += L) {
      if (reverse)
        apply<true>(x + 2 * j, y + 2 * j, sx, sy);
      else
        apply<false>(x + 2 * j, y + 2 * j, sx, sy);
    }
    return j;
  }
};
// For a batch of contiguous rows, transpose a tile at each boundary.
// This is useful when a row itself cannot fill the packed SIMD kernel.
template <class T> struct BatchGroup final : RowGroup<T> {
  using Layout = columns::Tile<T>;
  using O = typename Layout::O;
  using Z = typename Layout::Z;
  static constexpr int L = Layout::L;
  columns::Column<T> fft;
  bool reverse;
  T factor;
  BatchGroup(int n, int sign, T scale) : fft(n), reverse(sign < 0), factor(scale) {}
  template <bool Swap> void apply(const T *x, T *y, size_t sx, size_t sy) {
    auto a = fft.first.get();
    int j = 0;
    for (; j + L <= fft.n; j += L) {
      Z rows[L];
      for (int l = 0; l < L; l++) {
        auto z = Layout::load(x + l * sx + 2 * j);
        rows[l] = Swap ? Layout::exchange(z) : z;
      }
      Layout::transpose(rows, a + j);
    }
    for (; j < fft.n; j++) {
      T r[L], i[L];
      for (int l = 0; l < L; l++) {
        auto z = Pair<T>::load(x + Layout::map(l) * sx + 2 * j);
        r[l] = Swap ? z.i : z.r;
        i[l] = Swap ? z.r : z.i;
      }
      a[j] = {O::load(r), O::load(i)};
    }
    auto b = fft.apply(a);

    j = 0;
    for (; j + L <= fft.n; j += L) {
      Z rows[L];
      // Scale while the transposed results are still in registers.
      Layout::transpose(b + j, rows);
      if (factor != T(1))
        for (auto &z : rows)
          z = lane::times_scalar(z, factor);
      for (int l = 0; l < L; l++)
        Layout::store(y + l * sy + 2 * j,
                      Swap ? Layout::exchange(rows[l]) : rows[l]);
    }
    for (; j < fft.n; j++) {
      T r[L], i[L];
      O::store(r, Swap ? b[j].i : b[j].r);
      O::store(i, Swap ? b[j].r : b[j].i);
      for (int l = 0; l < L; l++)
        (Pair<T>{r[l], i[l]} * factor).store(y + Layout::map(l) * sy + 2 * j);
    }
  }
  size_t run(const T *x, T *y, size_t sx, size_t sy, size_t count) override {
    size_t j = 0;
    for (; j + L <= count; j += L) {
      if (reverse)
        apply<true>(x + j * sx, y + j * sy, sx, sy);
      else
        apply<false>(x + j * sx, y + j * sy, sx, sy);
    }
    return j;
  }
};
} // namespace
template <class T>
std::unique_ptr<RowGroup<T>> axis_plan(int n, int sign, size_t stride) {
  constexpr int L = 32 / sizeof(T);
  if (stride < L || n < 4 || n > 4096 || n % 11 == 0 || n % 13 == 0 ||
      residual(n) != 1)
    return {};
  // Deep columns at a regular cache-set stride benefit from the
  // cache-line-padded transpose in the ordinary axis executor.
  if (n > 48 * L && (stride * 2 * sizeof(T)) % 2048 == 0)
    return {};
  return std::make_unique<AxisGroup<T>>(n, sign);
}
template <class T>
std::unique_ptr<RowGroup<T>> complex_group_plan(int n, int sign, T factor) {
  constexpr int L = 32 / sizeof(T);
  if (n < 16 || n > 16384 || n % L == 0 || n % 11 == 0 || n % 13 == 0 ||
      residual(n) != 1)
    return {};
  return std::make_unique<BatchGroup<T>>(n, sign, factor);
}
template std::unique_ptr<RowGroup<double>> axis_plan(int, int, size_t);
template std::unique_ptr<RowGroup<float>> axis_plan(int, int, size_t);
template std::unique_ptr<RowGroup<double>> complex_group_plan(int, int, double);
template std::unique_ptr<RowGroup<float>> complex_group_plan(int, int, float);
} // namespace wtfft
