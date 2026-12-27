// Build against the gr-fft library and headers from the same checkout.
#include "../probe.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <gnuradio/fft/fft.h>
#include <random>
#include <stdexcept>
#include <vector>

template <bool Real> void run(int n, int batch) {
  using F =
      std::conditional_t<Real, gr::fft::fft_real_fwd, gr::fft::fft_complex_fwd>;
  using B =
      std::conditional_t<Real, gr::fft::fft_real_rev, gr::fft::fft_complex_rev>;
  F forward(n, 1, batch);
  B reverse(n, 1, batch);
  std::mt19937 rng(30);
  std::uniform_real_distribution<float> draw(-1, 1);
  for (int j = 0; j < batch; j++) {
    auto x = forward.get_inbuf(j);
    for (int i = 0; i < n; i++) {
      if constexpr (Real)
        x[i] = draw(rng);
      else
        x[i] = {draw(rng), draw(rng)};
    }
  }
  forward.execute();
  for (int j = 0; j < batch; j++)
    probe::capture(reinterpret_cast<const float *>(forward.get_outbuf(j)),
                   2 * (Real ? n / 2 + 1 : n));
  for (int j = 0; j < batch; j++)
    std::copy_n(forward.get_outbuf(j), Real ? n / 2 + 1 : n, reverse.get_inbuf(j));
  reverse.execute();
  double worst = 0;
  for (int j = 0; j < batch; j++) {
    double d = 0, s = 0;
    for (int i = 0; i < n; i++) {
      std::complex<double> a = forward.get_inbuf(j)[i], b = reverse.get_outbuf(j)[i];
      d += std::norm(b / double(n) - a);
      s += std::norm(a);
    }
    if (!(d < 1e-10 * s))
      throw std::runtime_error("round trip failed");
    worst = std::max(worst, std::sqrt(d / s));
  }
  using Clock = std::chrono::steady_clock;
  std::vector<double> times;
  int reps = std::max(1, 262144 / (n * batch));
  for (int round = -2; round < 31; round++) {
    auto start = Clock::now();
    for (int k = 0; k < reps; k++)
      forward.execute();
    double ns =
        std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    if (round >= 0)
      times.push_back(ns / (reps * batch));
  }
  std::sort(times.begin(), times.end());
  std::printf("%s,%d,%d,%.3f,%.7g\n", Real ? "r32" : "c64", n, batch,
              times[times.size() / 2], worst);
  std::fflush(stdout);
}
int main() {
  std::puts("kind,n,batch,median_ns,roundtrip_l2");
  auto lengths = probe::extra_lengths();
  if (lengths.empty())
    lengths = {256, 480, 1024, 2048, 4096, 8192, 16384, 65536};
  for (int batch : {1, 8})
    for (int n : lengths) {
      run<true>(n, batch);
      run<false>(n, batch);
    }
}
