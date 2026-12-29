#pragma once
#include "lanes.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>
namespace wtfft::columns {
template <class T> struct Tile;
inline constexpr int odd_radices[] = {17, 19, 23, 29, 31, 37,
                                      41, 43, 47, 53, 59, 61};
inline bool supported(int n) {
  int p = residual(n);
  if (p > 1)
    for (int h : odd_radices)
      while (p % h == 0)
        p /= h;
  return p == 1;
}
// DIF with the same bin of L independent transforms in each packet.
// Each stage scatters its output digit below the previous ones. The last
// stage has no phase factors and all bins are then in natural order.
template <class T, class Layout = Tile<T>, bool Extended = false> struct Column {
  using Z = typename Layout::Z;
  struct Stage {
    int w, r;
    std::vector<Pair<T>> table;
    std::vector<Pair<T>> roots;
    Stage(int n, int w, int r) : w(w), r(r) {
      if (r > 13) {
        int h = r / 2;
        table.reserve(h * h);
        for (int i = 1; i <= h; i++)
          for (int j = 1; j <= h; j++)
            table.push_back(Pair<T>::root(i * j, r));
      }
      int count = n / (r * w);
      roots.reserve(count * (r - 1));
      for (int j = 0; j < count; j++)
        for (int k = 1; k < r; k++)
          roots.push_back(Pair<T>::root(j * k, n / w));
    }
  };
  int n;
  std::vector<Stage> stages;
  std::unique_ptr<Z[]> first, second;
  explicit Column(int n) : n(n), first(new Z[n]), second(new Z[n]) {
    int width = 1;
    // Keep radix-four groups intact. Fuse a remaining factor of two
    // with a three or a five to avoid an entire read and write pass.
    for (int r : {4, 6, 10, 3, 5, 7, 11, 13, 2})
      while (n / width % r == 0) {
        stages.emplace_back(n, width, r);
        width *= r;
      }
    if constexpr (Extended) {
      for (int r : odd_radices)
        while (n / width % r == 0) {
          stages.emplace_back(n, width, r);
          width *= r;
        }
    }
    if (width != n || stages.empty())
      throw std::invalid_argument("Unsupported SIMD column length");
  }
  // Pair samples one through h with their reflections. Each frequency
  // and its negative share a cosine sum and opposite sine sums.
  template <bool Last>
  void direct(const Stage &p, const Z *__restrict x, Z *__restrict y) const {
    const int r = p.r, h = r / 2, step = n / r, w = p.w;
    for (int j = 0; j < step; j += w) {
      for (int t = 0; t < w; t++) {
        Z even[32], odd[32];
        auto z = x + j + t;
        auto out = y + j * r + t;
        auto dc = *z;
        for (int l = 0; l < h; ++l) {
          auto a = z[(1 + l) * step], b = z[(r - 1 - l) * step];
          even[l] = a + b;
          odd[l] = a - b;
          dc = dc + even[l];
        }
        *out = dc;
        auto put = [&](int k, Z v) {
          if constexpr (!Last)
            v = lane::rotate(v, p.roots[(j / w) * (r - 1) + k - 1]);
          out[k * w] = v;
        };
        for (int l = 0; l < h; l++) {
          Z a = *z, b{};
          auto c = p.table.data() + h * l;
          for (int k = 0; k < h; k++) {
            a = lane::add_scaled(a, even[k], c[k].r);
            b = lane::add_scaled(b, odd[k], c[k].i);
          }
          put(l + 1, {a.r - b.i, a.i + b.r});
          put(r - 1 - l, {a.r + b.i, a.i - b.r});
        }
      }
    }
  }
  template <int R, bool First = false, bool Last = false>
  void run(const Stage &p, const Z *__restrict x, Z *__restrict y) const {
    const int step = n / R;
    const int w = First ? 1 : Last ? step : p.w;
    auto roots = p.roots.data();
    for (int j = 0; j < step; j += w) {
      for (int t = 0; t < w; t++) {
        Z z[R];
        for (int l = 0; l < R; l++)
          z[l] = x[j + t + l * step];
        lane::dft<R>(z);
        y[j * R + t] = z[0];
        for (int l = 1; l < R; l++) {
          if constexpr (!Last)
            z[l] = lane::rotate(z[l], roots[l - 1]);
          y[j * R + t + l * w] = z[l];
        }
      }
      roots += R - 1;
    }
  }
  template <bool First, bool Last>
  void pass(const Stage &p, const Z *x, Z *y) const {
#define RADIX(R)                                                                    \
  case R:                                                                           \
    return run<R, First, Last>(p, x, y)
    switch (p.r) {
      RADIX(2);
      RADIX(3);
      RADIX(4);
      RADIX(5);
      RADIX(6);
      RADIX(7);
      RADIX(10);
    case 11:
      return run<11>(p, x, y);
    case 13:
      return run<13>(p, x, y);
    default:
      // The constructor permits the extended odd factors only when enabled.
      if constexpr (Extended)
        return direct<Last>(p, x, y);
      throw std::logic_error("Unsupported SIMD radix");
    }
#undef RADIX
  }
  // In a two-sided convolution with a short input the second half
  // of every column is zero. Drop those terms in the first pass.
  Z *half_input(const Z *x) {
    if (stages[0].r != 4 || stages.size() < 2)
      return apply(x);
    auto y = second.get();
    int m = n / 4;
    auto w = stages[0].roots.data();
    for (int j = 0; j < m; j++) {
      auto a = x[j], b = x[j + m];
      Z c{-b.i, b.r};
      y[4 * j] = a + b;
      y[4 * j + 1] = lane::rotate(a + c, w[3 * j]);
      y[4 * j + 2] = lane::rotate(a - b, w[3 * j + 1]);
      y[4 * j + 3] = lane::rotate(a - c, w[3 * j + 2]);
    }
    return remaining(y, first.get());
  }
  Z *apply(const Z *input) {
    // The input may be the first work buffer. The first pass always
    // writes to the second buffer before the first can be reused.
    Z *a = second.get(), *b = first.get();
    if (stages.size() == 1) {
      pass<true, true>(stages.front(), input, a);
      return a;
    }
    pass<true, false>(stages[0], input, a);
    return remaining(a, b);
  }
  Z *remaining(Z *a, Z *b) {
    for (size_t k = 1; k < stages.size(); k++) {
      if (k + 1 == stages.size())
        pass<false, true>(stages[k], a, b);
      else
        pass<false, false>(stages[k], a, b);
      std::swap(a, b);
    }
    return a;
  }
};
} // namespace wtfft::columns
