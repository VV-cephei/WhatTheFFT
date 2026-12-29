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
  std::vector<T> rotation;

  void combine(const T *x, T *out, T factor) const {
#ifdef WTFFT_HAVE_AVX2
    if (m >= 8 && has_avx2())
      return avx2_pairs(x, out, rotation.data(), m, factor);
#endif
    int first = 1;
#ifdef WTFFT_HAVE_SIMD128
    first = Packet<T>::mirrored(x, out, rotation.data(), m, factor);
#endif
    for (int k = first; k <= m / 2; k++) {
      auto p = Z::load(x + 2 * k), q = Z::load(x + 2 * (m - k)).conj();
      auto u = p + q, v = (p - q) * Z::load(rotation.data() + 2 * k);
      ((u + v) * factor).store(out + 2 * k);
      ((u - v).conj() * factor).store(out + 2 * (m - k));
    }
  }

  void forward(const T *x, T *out) {
    // Interpret consecutive pairs as x_even + i*x_odd. Mirrored bins
    // recover the two half-size spectra using one complex FFT.
    fft->run(x, out);
    // The compact result has room for the whole complex FFT. Each
    // mirrored pair is loaded before either of its bins is overwritten.
    out[2 * m] = (out[0] - out[1]) * scale;
    out[0] = (out[0] + out[1]) * scale;
    out[1] = out[2 * m + 1] = 0;
    combine(out, out, scale * T(0.5));
  }

  void backward(const T *x, T *out) {
    T *a = buf.data();
    // Omit both factors of 1/2 to give an unnormalized round trip of n,
    // including the endpoints where the imaginary components are ignored.
    a[0] = (x[0] + x[2 * m]) * scale;
    a[1] = (x[0] - x[2 * m]) * scale;
    combine(x, a, scale);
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
        fft(complex_plan<T>((n & 1) ? n : m, sign, T(1))),
        buf((n & 1) ? 2 * n : (sign > 0 ? n : 0)) {
    if (!(n & 1)) {
      rotation.resize(2 * (m / 2 + 1));
      for (int k = 1; k <= m / 2; k++) {
        auto w = Z::root(sign * k, n);
        Z{-sign * w.i, sign * w.r}.store(rotation.data() + 2 * k);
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
