#include "../probe.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <juce_dsp/juce_dsp.h>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
  using C = juce::dsp::Complex<float>;
  using Clock = std::chrono::steady_clock;
  std::mt19937 rng(11);
  std::uniform_real_distribution<float> draw(-1, 1);
  puts("n,task,median_ns,roundtrip_max");
  for (int order = 6; order <= 16; ++order) {
    juce::dsp::FFT plan(order);
    int n = plan.getSize();
    std::vector<C> x(n), y(n), z(n);
    std::vector<float> buffer(2 * n), audio(n);
    for (int i = 0; i < n; ++i) {
      x[i] = {draw(rng), draw(rng)};
      audio[i] = draw(rng);
    }
    for (int test = 0; test < 3; test++) {
      auto run = [&] {
        if (!test) {
          plan.perform(x.data(), y.data(), false);
          plan.perform(y.data(), z.data(), true);
        } else {
          std::copy(audio.begin(), audio.end(), buffer.begin());
          plan.performRealOnlyForwardTransform(buffer.data(), test == 1);
          plan.performRealOnlyInverseTransform(buffer.data());
        }
      };
      run();
      if (test == 0)
        probe::capture(reinterpret_cast<const float *>(y.data()), 2 * n);
      else {
        std::copy(audio.begin(), audio.end(), buffer.begin());
        plan.performRealOnlyForwardTransform(buffer.data(), test == 1);
        probe::capture(buffer.data(), test == 1 ? n + 2 : 2 * n);
        plan.performRealOnlyInverseTransform(buffer.data());
      }
      float error = 0;
      for (int i = 0; i < n; ++i) {
        float diff = !test ? std::abs(x[i] - z[i]) : std::abs(audio[i] - buffer[i]);
        if (!(diff < 2e-5f))
          throw std::runtime_error("FFT round trip");
        error = std::max(error, diff);
      }
      int reps = std::max(1, 65536 / n);
      std::vector<double> times;
      for (int i = -2; i < 21; i++) {
        auto start = Clock::now();
        for (int j = 0; j < reps; ++j)
          run();
        if (i >= 0)
          times.push_back(
              std::chrono::duration<double, std::nano>(Clock::now() - start)
                  .count() /
              reps);
      }
      std::sort(times.begin(), times.end());
      printf("%d,%s,%.3f,%.6g\n", n,
             !test       ? "c64"
             : test == 1 ? "r32-compact"
                         : "r32-full",
             times[times.size() / 2], error);
    }
    std::copy(audio.begin(), audio.end(), buffer.begin());
    plan.performRealOnlyForwardTransform(buffer.data(), false);
    for (int k = 1; k < n / 2; k++) {
      C a(buffer[2 * k], buffer[2 * k + 1]),
          b(buffer[2 * (n - k)], buffer[2 * (n - k) + 1]);
      if (!(std::abs(a - std::conj(b)) < 0.001f))
        throw std::runtime_error("Hermitian symmetry");
    }
  }
}
