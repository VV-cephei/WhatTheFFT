#pragma once
#include "../rader.hpp"
#include "columns.hpp"
namespace wtfft::columns {
// A positive DFT and its conjugate perform the cyclic convolution
// of the nonzero input bins in the order of a generator modulo n.
template <class T, class Layout> struct PrimeColumn {
  using Z = typename Layout::Z;
  using O = typename Layout::O;
  int n;
  std::unique_ptr<Z[]> first;
  Column<T, Layout> fft;
  std::vector<int> order;
  std::vector<Pair<T>> spectrum;
  explicit PrimeColumn(int n)
      : n(n), first(new Z[n]), fft(n - 1), order(rader_indices(n)), spectrum(n - 1) {
    auto x = fft.first.get();
    for (int j = 0; j < n - 1; j++) {
      auto p = Pair<T>::root(order[j], n);
      x[j] = {O::splat(p.r), O::splat(p.i)};
    }
    auto y = fft.apply(x);
    for (int j = 0; j < n - 1; j++)
      spectrum[j] = {y[j].r[0] / (n - 1), y[j].i[0] / (n - 1)};
  }
  Z *apply(Z *input) {
    auto a = fft.first.get();
    const int m = n - 1;
    for (int j = 0; j < m; j++)
      a[j] = input[order[m - j]];
    auto p = fft.apply(a);
    auto zero = input[0];
    input[0] = zero + p[0];
    for (int j = 0; j < m; j++) {
      Z t = lane::rotate(p[j], spectrum[j]);
      a[j] = {t.r, -t.i};
    }
    p = fft.apply(a);
    for (int j = 0; j < m; j++)
      input[order[j]] = {zero.r + p[j].r, zero.i - p[j].i};
    return input;
  }
};
} // namespace wtfft::columns
