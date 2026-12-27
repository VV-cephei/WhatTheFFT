#pragma once
#include "kernel.hpp"
#include <vector>
namespace wtfft {
template <class T> class Real final : public Kernel<T> {
  using Z = Pair<T>;
  int n, m;
  T scale;
  bool inverse;
  KernelPtr<T> fft;
  std::vector<T> buf;
  std::vector<Z> rotation;

  void forward(const T *x, T *out) {
    // Interpret consecutive pairs as x_even + i*x_odd. Mirrored bins
    // recover the two half-size spectra using one complex FFT.
    fft->run(x, buf.data());
    const T *a = buf.data();
    out[0] = (a[0] + a[1]) * scale;
    out[2 * m] = (a[0] - a[1]) * scale;
    out[1] = out[2 * m + 1] = 0;
    T half = scale * T(0.5);
    for (int k = 1; k <= m / 2; k++) {
      auto p = Z::load(a + 2 * k), q = Z::load(a + 2 * (m - k)).conj();
      auto u = p + q, v = (p - q) * rotation[k];
      ((u + v) * half).store(out + 2 * k);
      ((u - v).conj() * half).store(out + 2 * (m - k));
    }
  }

  void backward(const T *x, T *out) {
    T *a = buf.data();
    // Omit both factors of 1/2 to give an unnormalized round trip of n,
    // including the endpoints where the imaginary components are ignored.
    a[0] = (x[0] + x[2 * m]) * scale;
    a[1] = (x[0] - x[2 * m]) * scale;
    for (int k = 1; k <= m / 2; k++) {
      auto p = Z::load(x + 2 * k), q = Z::load(x + 2 * (m - k)).conj();
      auto u = p + q, v = (p - q) * rotation[k];
      ((u + v) * scale).store(a + 2 * k);
      ((u - v).conj() * scale).store(a + 2 * (m - k));
    }
    fft->run(a, out);
  }

  void odd(const T *x, T *out) {
    T *a = buf.data();
    if (inverse) {
      a[0] = x[0];
      a[1] = 0;
      for (int k = 1; k <= m; k++) {
        auto z = Z::load(x + 2 * k);
        z.store(a + 2 * k);
        z.conj().store(a + 2 * (n - k));
      }
      fft->run(a, a);
      for (int j = 0; j < n; j++)
        out[j] = a[2 * j] * scale;
    } else {
      for (int j = 0; j < n; j++) {
        a[2 * j] = x[j];
        a[2 * j + 1] = 0;
      }
      fft->run(a, a);
      for (int j = 0; j < 2 * (m + 1); j++)
        out[j] = a[j] * scale;
      out[1] = 0;
    }
  }

public:
  Real(int n, int sign, T scale)
      : n(n), m(n / 2), scale(scale), inverse(sign > 0),
        fft(complex_plan<T>((n & 1) ? n : m, sign, T(1))), buf((n & 1) ? 2 * n : n) {
    if (!(n & 1)) {
      rotation.resize(m / 2 + 1);
      for (int k = 1; k <= m / 2; k++) {
        auto w = Z::root(sign * k, n);
        rotation[k] = {-sign * w.i, sign * w.r};
      }
    }
  }
  void run(const T *in, T *out) override {
    if (n & 1)
      odd(in, out);
    else if (inverse)
      backward(in, out);
    else
      forward(in, out);
  }
  const char *name() const noexcept override { return fft->name(); }
};
} // namespace wtfft
