#pragma once
#include "../rader.hpp"
#include "columns.hpp"
namespace wtfft {
// SIMD lanes are adjacent independent columns of the same prime length.
// Permute them as packets, convolve using two positive FFTs, then restore
// the Stockham order expected by the remaining mixed-radix passes.
template <class T> class BatchRader {
  using U = columns::Tile<T>;
  using Z = typename U::Z;
  using O = typename U::O;
  using P = Pair<T>;
  static constexpr int L = U::L;
  int n, m;
  columns::Column<T> fft;
  std::vector<int> idx;
  std::vector<P> spectrum;
  std::unique_ptr<Z[]> result;

public:
  BatchRader(int n, int sign)
      : n(n), m(n - 1), fft(m), idx(rader_indices(n)), spectrum(m),
        result(new Z[n]) {
    auto a = fft.first.get();
    for (int j = 0; j < m; j++) {
      auto z = P::root(sign * idx[j], n);
      a[j] = {O::splat(z.r), O::splat(z.i)};
    }
    auto b = fft.apply(a);
    for (int j = 0; j < m; j++) {
      T r[L], im[L];
      O::store(r, b[j].r);
      O::store(im, b[j].i);
      spectrum[j] = {r[0] / m, im[0] / m};
    }
  }

private:
  template <bool Partial> void apply(const T *x, T *y, int groups) {
    // Partial packets are at least half full. Only the last input row
    // needs padding. Other loads may include samples from the next row,
    // but no arithmetic combines distinct lanes of a column transform.
    T last[2 * L] = {};
    if constexpr (Partial)
      std::copy_n(x + 2 * m * groups, 2 * groups, last);
    for (int j = 0; j < groups; j += L) {
      int i = Partial ? 0 : std::min(j, groups - L);
      auto a = fft.first.get();
      Z zero = U::load(x + 2 * i);
      for (int t = 0; t < m; t++) {
        int k = idx[m - t];
        auto src = x + 2 * (groups * k + i);
        a[t] = U::load(Partial && k == m ? last : src);
      }
      auto p = fft.apply(a);
      result[0] = zero + p[0];
      // Conjugating the product makes the second FFT an inverse
      // after conjugating once more. The filter includes the 1/m.
      for (int t = 0; t < m; t++) {
        auto z = lane::rotate(p[t], spectrum[t]);
        a[t] = {z.r, -z.i};
      }
      p = fft.apply(a);
      for (int t = 0; t < m; t++)
        result[idx[t]] = {zero.r + p[t].r, zero.i - p[t].i};
      // The last tile may repeat earlier outputs. Input and output
      // are separate and each store stays in its own row.
      for (int t = 0; t < n; t += L) {
        int l = std::min(t, n - L);
        Z values[L];
        U::transpose(result.get() + l, values);
        for (int k = 0; k < (Partial ? groups : L); k++)
          U::store(y + 2 * ((i + k) * n + l), values[k]);
      }
    }
  }

public:
  void run(const T *x, T *y, int groups) {
    if (groups < L)
      apply<true>(x, y, groups);
    else
      apply<false>(x, y, groups);
  }
};
} // namespace wtfft
