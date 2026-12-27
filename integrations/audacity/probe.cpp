// Compile together with Audacity's RealFFTf.cpp.
#include "../probe.hpp"
#include "au3-fft/RealFFTf.h"
#include <cmath>
#include <random>

int main() {
  std::mt19937 rng(89);
  std::uniform_real_distribution<float> draw(-1, 1);
  std::puts("task,n,median_ns,roundtrip_l2");
  for (size_t n = 64; n <= 65536; n *= 2) {
    auto plan = GetFFT(n);
    auto h = plan.get();
    std::vector<float> signal(n), window(n), buf(n), real(n / 2 + 1),
        imag(n / 2 + 1), out(n);
    for (size_t i = 0; i < n; ++i) {
      signal[i] = draw(rng);
      window[i] = 0.5 - 0.5 * std::cos(6.283185307179586 * i / n);
    }
    auto forward = [&] {
      for (size_t i = 0; i < n; i++)
        buf[i] = window[i] * signal[i];
      RealFFTf(buf.data(), h);
      ReorderToFreq(h, buf.data(), real.data(), imag.data());
    };
    auto inverse = [&] {
      buf[0] = real.front();
      buf[1] = real.back();
      for (size_t k = 1; k < n / 2; k++) {
        buf[2 * k] = real[k];
        buf[2 * k + 1] = imag[k];
      }
      InverseRealFFTf(buf.data(), h);
      ReorderToTime(h, buf.data(), out.data());
    };
    forward();
    probe::capture(buf.data(), n);
    probe::capture(real.data(), real.size());
    probe::capture(imag.data(), imag.size());
    inverse();
    probe::capture(out.data(), n);
    double s = 0, d = 0;
    for (size_t i = 0; i < n; ++i) {
      double x = window[i] * signal[i];
      s += x * x;
      d += (out[i] - x) * (out[i] - x);
    }
    if (!(d < 1e-10 * s))
      throw std::runtime_error("RealFFTf round trip");
    int reps = int(65536 / n);
    printf("analysis,%zu,%.3f,%.7g\n", n, probe::median_ns(forward, reps),
           std::sqrt(d / s));
    printf("synthesis,%zu,%.3f,%.7g\n", n, probe::median_ns(inverse, reps),
           std::sqrt(d / s));
  }
}
