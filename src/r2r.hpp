#pragma once
#include "kernel.hpp"
#include "whatthefft.h"
#include <vector>

namespace wtfft {

// Types II and III are transposes up to the endpoint weights. An inverse
// exchanges them. Types I and IV are their own inverses up to scaling.
inline int trig_type(wtfft_basis basis, int sign) {
  int type = (int(basis) - 1) % 4 + 1;
  return sign > 0 && (type == 2 || type == 3) ? 5 - type : type;
}

inline int trig_length(int n, int type, bool sine) {
  if (type == 1)
    return sine ? 2 * (n + 1) : 2 * (n - 1);
  if (type == 4)
    return n % 2 ? 2 * n : n / 2;
  return n;
}

template <class T> class Trig final : public Kernel<T> {
  using P = Pair<T>;
  int n, type;
  bool sine;
  T scale, edge;
  KernelPtr<T> fft;
  std::vector<T> work, buf;
  std::vector<P> phase;
  std::vector<T> matrix;

  template <class In, class Out> void first(In x, Out y) {
    if (sine) {
      work[0] = work[n + 1] = 0;
      for (int j = 0; j < n; j++) {
        work[j + 1] = x[j];
        work[2 * n + 1 - j] = -x[j];
      }
      fft->run(work.data(), buf.data());
      for (int k = 0; k < n; k++)
        y[k] = -buf[2 * k + 3] * scale;
    } else {
      work[0] = x[0] * edge;
      work[n - 1] = x[n - 1] * edge;
      for (int j = 1; j < n - 1; j++)
        work[j] = work[2 * n - 2 - j] = x[j];
      fft->run(work.data(), buf.data());
      for (int k = 0; k < n; k++)
        y[k] = buf[2 * k] * scale;
      y[0] /= edge;
      y[n - 1] /= edge;
    }
  }

  // Reorder even samples followed by reversed odd samples. A phase
  // rotation of each positive bin supplies both real output coefficients.
  // Alternating input signs and reversing the output gives DST-II.
  template <bool Sine, class In, class Out> void second(In x, Out y) {
    for (int j = 0; j < n / 2; j++) {
      work[j] = x[2 * j];
      work[n - 1 - j] = Sine ? -x[2 * j + 1] : x[2 * j + 1];
    }
    if (n % 2)
      work[n / 2] = x[n - 1];
    fft->run(work.data(), buf.data());
    y[Sine ? n - 1 : 0] = T(2) * buf[0] * scale / edge;
    for (int k = 1; k <= (n - 1) / 2; k++) {
      auto z = P::load(buf.data() + 2 * k) * phase[k].conj();
      y[Sine ? n - 1 - k : k] = T(2) * z.r * scale;
      y[Sine ? k - 1 : n - k] = -T(2) * z.i * scale;
    }
    if (n % 2 == 0)
      y[Sine ? n / 2 - 1 : n / 2] = std::sqrt(T(2)) * buf[n] * scale;
  }
  template <bool Sine, class In, class Out> void third(In x, Out y) {
    work[0] = x[Sine ? n - 1 : 0] * edge;
    work[1] = 0;
    for (int k = 1; k <= (n - 1) / 2; k++) {
      P z{x[Sine ? n - 1 - k : k], -x[Sine ? k - 1 : n - k]};
      (z * phase[k]).store(work.data() + 2 * k);
    }
    if (n % 2 == 0) {
      work[n] = std::sqrt(T(2)) * x[Sine ? n / 2 - 1 : n / 2];
      work[n + 1] = 0;
    }
    fft->run(work.data(), buf.data());
    for (int j = 0; j < n / 2; j++) {
      y[2 * j] = buf[j] * scale;
      y[2 * j + 1] = buf[n - 1 - j] * (Sine ? -scale : scale);
    }
    if (n % 2)
      y[n - 1] = buf[n / 2] * scale;
  }

  template <bool Sine, class In, class Out> void fourth(In x, Out y) {
    if (n % 2) {
      // Odd lengths use the odd coefficients of a zero-padded DCT-II.
      for (int j = 0; j <= n / 2; j++)
        work[j] = x[2 * j];
      for (int j = 0; j < n / 2; j++)
        work[2 * n - 1 - j] = Sine ? -x[2 * j + 1] : x[2 * j + 1];
      fft->run(work.data(), buf.data());
      for (int j = 0; j <= n / 2; j++) {
        int k = 2 * j + 1;
        auto z = P::load(buf.data() + 2 * k) * phase[j].conj();
        y[Sine ? n - 1 - j : j] = T(2) * z.r * scale;
        if (k < n)
          y[Sine ? j : n - 1 - j] = -T(2) * z.i * scale;
      }
    } else {
      // For N even, pair samples 2j and N-1-2j. Frequencies 2k and
      // N-1-2k are the two components of one rotated complex FFT bin.
      for (int j = 0; j < n / 2; j++) {
        P z{x[2 * j], Sine ? x[n - 1 - 2 * j] : -x[n - 1 - 2 * j]};
        (z * phase[j]).store(work.data() + 2 * j);
      }
      fft->run(work.data(), buf.data());
      for (int k = 0; k < n / 2; k++) {
        auto z = P::load(buf.data() + 2 * k) * phase[n / 2 + k];
        y[Sine ? n - 1 - 2 * k : 2 * k] = T(2) * z.r * scale;
        y[Sine ? 2 * k : n - 1 - 2 * k] = T(2) * z.i * scale;
      }
    }
  }

public:
  Trig(int n, wtfft_basis basis, int sign, T scale, bool orthogonalize)
      : n(n), type(trig_type(basis, sign)), sine(basis >= WTFFT_DST_I), scale(scale),
        edge(orthogonalize ? std::sqrt(T(2)) : T(1)) {
    int m = trig_length(n, type, sine);
    bool half = type == 4 && n % 2 == 0;
    fft = half ? complex_plan<T>(m, 1, T(1))
               : real_plan<T>(m, type == 3 ? 1 : -1, T(1));
    int size = half ? n : m + 2;
    work.resize(size);
    buf.resize(size);
    if (type == 2 || type == 3) {
      phase.resize(n / 2 + 1);
      for (int j = 1; j <= n / 2; j++)
        phase[j] = P::root(j, 4 * n);
    } else if (type == 4) {
      if (half) {
        phase.resize(n);
        for (int j = 0; j < n / 2; j++) {
          phase[j] = P::root(j, 2 * n);
          phase[n / 2 + j] = P::root(4 * j + 1, 8 * n);
        }
      } else {
        phase.resize(n / 2 + 1);
        for (int j = 0; j <= n / 2; j++)
          phase[j] = P::root(2 * j + 1, 8 * n);
      }
    }
    // For small tiles, amortize the basis construction over the plan.
    // Applying the transform to impulses keeps the endpoint conventions
    // identical to the FFT reduction. Pad to a fixed vector width.
    if (n <= 16) {
      int width = n <= 8 ? 8 : 16;
      matrix.resize(n * width);
      std::vector<T> impulse(n);
      for (int j = 0; j < n; j++) {
        impulse[j] = 1;
        reduce(impulse.data(), matrix.data() + j * width);
        impulse[j] = 0;
      }
    }
  }
  template <typename Value> struct Row {
    Value *data;
    size_t step;
    Value &operator[](size_t i) const { return data[i * step]; }
  };
  void run(const T *x, T *y) override { transform(x, y); }
  void strided(const T *x, T *y, size_t step) {
    transform(Row<const T>{x, step}, Row<T>{y, step});
  }
  template <int Width, class In, class Out> void small(In x, Out y) const {
    T sums[Width] = {};
    for (int j = 0; j < n; j++) {
      T value = x[j];
      for (int k = 0; k < Width; k++)
        sums[k] += value * matrix[j * Width + k];
    }
    for (int k = 0; k < n; k++)
      y[k] = sums[k];
  }
  template <class In, class Out> void transform(In x, Out y) {
    if (n <= 8)
      return small<8>(x, y);
    if (n <= 16)
      return small<16>(x, y);
    reduce(x, y);
  }
  template <class In, class Out> void reduce(In x, Out y) {
    switch (type) {
    case 1:
      return first(x, y);
    case 2:
      return sine ? second<true>(x, y) : second<false>(x, y);
    case 3:
      return sine ? third<true>(x, y) : third<false>(x, y);
    default:
      return sine ? fourth<true>(x, y) : fourth<false>(x, y);
    }
  }
  const char *name() const noexcept override {
    return matrix.empty() ? fft->name() : "direct-r2r";
  }
};
} // namespace wtfft
