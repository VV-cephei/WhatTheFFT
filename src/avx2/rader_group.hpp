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
  template <bool Partial, bool Final = false, bool Scale = false>
  void apply(const T *x, T *y, int groups, const Z *tw = nullptr, T factor = T(1)) {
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
        if constexpr (Final)
          a[t] = U::mul(a[t], *tw++);
      }
      auto p = fft.apply(a);
      auto put = [&](int k, Z z) {
        if constexpr (Final) {
          if constexpr (Scale)
            z = lane::times_scalar<T>(z, factor);
          U::store(y + 2 * (k * groups + i), z);
        } else
          result[k] = z;
      };
      put(0, zero + p[0]);
      // Conjugating the product makes the second FFT an inverse
      // after conjugating once more. The filter includes the 1/m.
      for (int t = 0; t < m; t++) {
        auto z = lane::rotate(p[t], spectrum[t]);
        a[t] = {z.r, -z.i};
      }
      p = fft.apply(a);
      for (int t = 0; t < m; t++)
        put(idx[t], {zero.r + p[t].r, zero.i - p[t].i});
      if constexpr (Final)
        continue;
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
  int bin(int t) const { return idx[m - t]; }
  template <bool Scale>
  void finish(const T *x, T *y, int groups, const Z *w, T factor) {
    apply<false, true, Scale>(x, y, groups, w, factor);
  }
  void run(const T *x, T *y, int groups) {
    if (groups < L)
      apply<true>(x, y, groups);
    else
      apply<false>(x, y, groups);
  }
};

// Small odd-length transform, direct cosine/sine sums of paired inputs.
// Pair sums and differences occupy the first half of the scratch buffer.
template <class T> struct DirectPrime {
  using U = columns::Tile<T>;
  using Z = typename U::Z;
  using O = typename U::O;
  using P = Pair<T>;
  static constexpr int L = U::L;
  int n, h;
  std::vector<P> coeff;
  std::vector<Z> tmp;
  DirectPrime(int n, int sign) : n(n), h(n / 2), coeff(h * h), tmp(2 * n) {
    for (int t = 1; t <= h; t++)
      for (int k = 1; k <= h; k++)
        coeff[(t - 1) * h + k - 1] = P::root(sign * k * t, n);
  }
  int bin(int t) const { return t + 1; }
  // Accumulate two frequencies at once so the input packet feeds
  // two independent chains of fused multiply-adds. The even and odd
  // parts recover both k and n-k without a second dot product.
  template <int W>
  inline __attribute__((always_inline)) void sums(int first, const Z *ar, Z *out,
                                                  Z zero) const {
    Z a[W], b[W]{};
    for (int j = 0; j < W; j++)
      a[j] = zero;
    for (int t = 0; t < h; t++) {
      for (int j = 0; j < W; j++) {
        auto w = coeff[(first + j) * h + t];
        a[j] = lane::add_scaled<T>(a[j], ar[t], w.r);
        b[j] = lane::add_scaled<T>(b[j], ar[t + h], w.i);
      }
    }
    for (int j = 0; j < W; j++) {
      out[first + j + 1] = {a[j].r - b[j].i, a[j].i + b[j].r};
      out[n - first - j - 1] = {a[j].r + b[j].i, a[j].i - b[j].r};
    }
  }
  template <bool Rotate> Z *eval(const T *src, int stride, const Z *w) {
    auto a = tmp.data(), out = a + n;
    Z zero = U::load(src), dc = zero;
    for (int j = 0; j < h; j++) {
      Z x = U::load(src + 2 * stride * (j + 1));
      Z y = U::load(src + 2 * stride * (n - 1 - j));
      if constexpr (Rotate) {
        x = U::mul(x, w[j]);
        y = U::mul(y, w[n - 2 - j]);
      }
      a[j] = x + y;
      a[j + h] = x - y;
      dc = dc + a[j];
    }
    out[0] = dc;
    int t = 0;
    constexpr int W = 2;
    for (; t + W <= h; t += W)
      sums<W>(t, a, out, zero);
    for (; t < h; t++)
      sums<1>(t, a, out, zero);
    return out;
  }
  void run(const T *x, T *y, int groups) {
    for (int j = 0; j < groups; j += L) {
      int i = std::min(j, groups - L);
      auto a = eval<false>(x + 2 * i, groups, nullptr);
      for (int t = 0; t < n; t += L) {
        int l = std::min(t, n - L);
        Z v[L];
        U::transpose(a + l, v);
        for (int k = 0; k < L; k++)
          U::store(y + 2 * ((i + k) * n + l), v[k]);
      }
    }
  }
  template <bool Scale>
  void finish(const T *x, T *y, int groups, const Z *w, T factor) {
    for (int j = 0; j < groups; j += L) {
      int i = std::min(j, groups - L);
      auto a = eval<true>(x + 2 * i, groups, w);
      for (int k = 0; k < n; k++) {
        Z z = a[k];
        if constexpr (Scale)
          z = lane::times_scalar<T>(z, factor);
        U::store(y + 2 * (k * groups + i), z);
      }
      w += n - 1;
    }
  }
};

// Both variants transpose on the first pass. The final pass instead
// consumes a stage rotation per nonzero input, and writes natural order.
template <class T> class PrimeStage {
  using Z = typename columns::Tile<T>::Z;
  std::unique_ptr<DirectPrime<T>> direct;
  std::unique_ptr<BatchRader<T>> rader;

public:
  PrimeStage(int length, int sign, bool full = true) {
    if (full && direct_columns(length))
      direct = std::make_unique<DirectPrime<T>>(length, sign);
    else
      rader = std::make_unique<BatchRader<T>>(length, sign);
  }
  int bin(int t) const { return direct ? direct->bin(t) : rader->bin(t); }
  void run(const T *x, T *y, int groups) {
    if (direct)
      direct->run(x, y, groups);
    else
      rader->run(x, y, groups);
  }
  template <bool Scale>
  void finish(const T *x, T *y, int groups, const Z *w, T scale) {
    if (direct)
      direct->template finish<Scale>(x, y, groups, w, scale);
    else
      rader->template finish<Scale>(x, y, groups, w, scale);
  }
};
// Decompose n=p*q instead of padding the entire residual for Bluestein.
// After the p-point pass the contiguous packets hold neighboring p bins.
// Store rotations in the q transform's input order, including a repeated
// final partial packet. The separate intermediate permits in-place use.

template <class T> class PrimePair final : public Kernel<T> {
  using U = columns::Tile<T>;
  using Z = typename U::Z;
  static constexpr int L = U::L;
  int p, q;
  PrimeStage<T> rows, cols;
  std::vector<T> tmp;
  std::vector<Z> tw;
  T factor;

public:
  PrimePair(int p, int q, int sign, T factor)
      : p(p), q(q), rows(p, sign), cols(q, sign), tmp(2 * p * q), factor(factor) {
    tw.reserve((p + L - 1) / L * (q - 1));
    for (int j = 0; j < p; j += L) {
      int first = std::min(j, p - L);
      for (int t = 0; t < q - 1; t++) {
        int k = cols.bin(t);
        T v[2 * L];
        for (int lane = 0; lane < L; lane++)
          Pair<T>::root(sign * k * (first + lane), p * q).store(v + 2 * lane);
        tw.push_back(U::load(v));
      }
    }
  }
  void run(const T *x, T *y) override {
    rows.run(x, tmp.data(), q);
    if (factor == T(1))
      cols.template finish<false>(tmp.data(), y, p, tw.data(), factor);
    else
      cols.template finish<true>(tmp.data(), y, p, tw.data(), factor);
  }
  const char *name() const noexcept override { return "avx2-prime-pair"; }
};
} // namespace wtfft
