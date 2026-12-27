#pragma once
#include "kernel.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace wtfft {

// Mixed-radix Stockham autosort. A stage reads r groups at distance n/r
// and writes a contiguous block of r * width samples per twiddle index.
// The width grows by r, so the last pass produces natural frequency order.
template <class T> class Mixed final : public Kernel<T> {
  using Z = Pair<T>;
  struct Stage {
    int radix, width;
    std::vector<Z> tw;
    std::array<Z, 13> roots{};
    Stage(int r, int width, int m, int sign) : radix(r), width(width) {
      for (int i = 0; i < r; i++)
        roots[i] = Z::root(sign * i, r);
      tw.reserve((m / r - 1) * (r - 1));
      for (int j = 1; j < m / r; j++)
        for (int k = 1; k < r; k++)
          tw.push_back(Z::root(sign * j * k, m));
    }
  };
  int n, sign;
  T scale;
  std::vector<Stage> stages;
  std::vector<T> scratch;

  template <int R> inline void butterfly(Z *x, const Stage &s) const {
    if constexpr (R == 2) {
      auto a = x[0];
      x[0] = a + x[1];
      x[1] = a - x[1];
    } else if constexpr (R == 4) {
      auto a = x[0] + x[2], b = x[0] - x[2], c = x[1] + x[3], d = x[1] - x[3];
      Z t = {-sign * d.i, sign * d.r};
      x[0] = a + c;
      x[2] = a - c;
      x[1] = b + t;
      x[3] = b - t;
    } else {
      // Odd radices. Pair mirrored inputs so the two output frequencies
      // share their cosine and sine sums.
      constexpr int h = R / 2;
      Z sums[h], diff[h];
      Z dc = x[0];
      for (int k = 0; k < h; k++) {
        sums[k] = x[1 + k] + x[R - 1 - k];
        auto d = x[1 + k] - x[R - 1 - k];
        diff[k] = {-d.i, d.r};
        dc = dc + sums[k];
      }
      for (int j = 1; j <= h; j++) {
        Z a = x[0], b = {};
        for (int k = 0; k < h; k++) {
          auto w = s.roots[j * (1 + k) % R];
          a = a + sums[k] * w.r;
          b = b + diff[k] * w.i;
        }
        x[j] = a + b;
        x[R - j] = a - b;
      }
      x[0] = dc;
    }
  }
  template <int R, bool Last> void pass(const Stage &s, const T *in, T *out) const {
    int step = n / R;
    const Z *w = s.tw.data();
    for (int j = 0; j < step; j += s.width) {
      for (int t = 0; t < s.width; t++) {
        Z x[R];
        for (int k = 0; k < R; k++)
          x[k] = Z::load(in + 2 * (j + t + k * step));
        butterfly<R>(x, s);
        if constexpr (!Last) {
          if (j)
            for (int k = 1; k < R; k++)
              x[k] = x[k] * w[k - 1];
        } else if (scale != T(1)) {
          for (auto &v : x)
            v = v * scale;
        }
        for (int k = 0; k < R; k++)
          x[k].store(out + 2 * (j * R + k * s.width + t));
      }
      if constexpr (!Last)
        if (j)
          w += R - 1;
    }
  }
  template <bool Last> void stage(const Stage &s, const T *in, T *out) const {
    switch (s.radix) {
    case 2:
      return pass<2, Last>(s, in, out);
    case 3:
      return pass<3, Last>(s, in, out);
    case 4:
      return pass<4, Last>(s, in, out);
    case 5:
      return pass<5, Last>(s, in, out);
    case 7:
      return pass<7, Last>(s, in, out);
    case 11:
      return pass<11, Last>(s, in, out);
    case 13:
      return pass<13, Last>(s, in, out);
    }
  }

public:
  static std::vector<int> factors(int n) {
    std::vector<int> radices;
    for (int r : {4, 2, 3, 5, 7, 11, 13}) {
      while (n % r == 0) {
        radices.push_back(r);
        n /= r;
      }
    }
    if (n > 1)
      return {};
    return radices;
  }
  Mixed(int n, int sign, T scale, const std::vector<int> &radices)
      : n(n), sign(sign), scale(scale) {
    int width = 1;
    stages.reserve(radices.size());
    for (int r : radices) {
      stages.emplace_back(r, width, n / width, sign);
      width *= r;
    }
    if (stages.size() > 1)
      scratch.resize(2 * n);
  }
  void run(const T *in, T *out) override {
    if (n == 1) {
      (Z::load(in) * scale).store(out);
      return;
    }
    const size_t passes = stages.size();
    T *dest = (passes > 1 && (in == out || !(passes & 1))) ? scratch.data() : out;
    for (size_t i = 0; i + 1 < passes; i++) {
      stage<false>(stages[i], in, dest);
      in = dest;
      dest = dest == out ? scratch.data() : out;
    }
    // A last-stage butterfly reads all its inputs before writing to the
    // very same positions, including when an in-place call has odd parity.
    stage<true>(stages.back(), in, out);
  }
  const char *name() const noexcept override { return "mixed-radix"; }
};

// Bluestein converts lengths with large prime factors to a convolution.
// Use conjugation to reuse a single negative-exponent convolution plan.
template <class T> class Bluestein final : public Kernel<T> {
  using Z = Pair<T>;
  int n, m = 1;
  KernelPtr<T> fft;
  std::vector<Z> chirp;
  std::vector<T> spectrum, work;

public:
  Bluestein(int n, int sign, T scale) : n(n), chirp(n) {
    while (m < 2 * n - 1)
      m *= 2;
    // Keep the power-of-two kernel unless a 2,3,5-smooth convolution
    // saves at least a quarter of its workspace. Requiring a multiple of
    // 16 also keeps all radix-4 SIMD groups full. The padded support
    // must still contain the entire two-sided chirp (2*n - 1 samples).
    const int limit = 3 * m / 4;
    if (m >= 1024 && 2 * n - 1 <= limit) {
      for (int a = 16; a <= limit; a *= 3)
        for (int b = a; b <= limit; b *= 5) {
          int length = b;
          while (length < 2 * n - 1)
            length *= 2;
          if (length <= limit)
            m = std::min(m, length);
        }
    }
    fft = complex_plan<T>(m, -1, T(1));
    work.resize(2 * m);
    spectrum.resize(2 * m);
    for (int j = 0; j < n; j++) {
      int k = int((std::int64_t(j) * j) % (2 * n));
      chirp[j] = Z::root(sign * k, 2 * n);
      auto w = chirp[j].conj();
      w.store(work.data() + 2 * j);
      if (j)
        w.store(work.data() + 2 * (m - j));
    }
    fft->run(work.data(), spectrum.data());
    for (auto &x : spectrum)
      x *= scale / T(m);
  }
  void run(const T *in, T *out) override {
    T *a = work.data();
    for (int j = 0; j < n; j++)
      (Z::load(in + 2 * j) * chirp[j]).store(a + 2 * j);
    std::fill(a + 2 * n, a + 2 * m, T(0));
    fft->run(a, a);
    for (int j = 0; j < 2 * m; j += 2)
      (Z::load(a + j) * Z::load(spectrum.data() + j)).conj().store(a + j);
    fft->run(a, a);
    for (int j = 0; j < n; j++)
      (Z::load(a + 2 * j).conj() * chirp[j]).store(out + 2 * j);
  }
  const char *name() const noexcept override { return "bluestein"; }
};
} // namespace wtfft
