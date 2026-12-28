#include "whatthefft.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

template <class T> void test() {
  using FFT = whatthefft::Plan<T>;
  using C = std::complex<T>;
  std::mt19937 generator(7);
  std::uniform_real_distribution<T> rand(-1, 1);
  auto close = [](auto a, auto b) {
    return std::abs(a - b) < 100 * std::numeric_limits<T>::epsilon();
  };
  for (int n : {1,    2,     3,     4,     5,      7,      8,      9,      11,
                13,   16,    17,    23,    32,     48,     64,     75,     128,
                243,  256,   512,   625,   997,    1024,   1536,   2048,   4096,
                8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576}) {
    FFT f(n), b(n, WTFFT_BACKWARD, 1.0 / n);
    std::vector<C> x(2 * n), y(2 * n);
    for (auto &v : x)
      v = C(rand(generator), rand(generator));
    f.many(x.data(), y.data(), 2);
    b.many(y.data(), y.data(), 2);
    if (!std::equal(x.begin(), x.end(), y.begin(), close))
      throw std::runtime_error("complex round trip");
  }
  // Overlapping analysis windows, repeated inputs, padded output and a
  // padded in-place inverse. Protect the gaps with distinct sentinels.
  for (int n : {16, 45, 70, 143, 315, 480, 978}) {
    FFT f(n, WTFFT_FORWARD, 1, WTFFT_R2C), b(n, WTFFT_BACKWARD, 1.0 / n, WTFFT_C2R);
    const int bins = n / 2 + 1, pitch = bins + 5, count = 17;
    const C sentinel(-41, 53);
    for (int step : {0, n / 2, n + 7}) {
      std::vector<T> x(n + (count - 1) * step);
      for (auto &a : x)
        a = rand(generator);
      const auto original = x;
      std::vector<C> y(count * pitch, sentinel), reference(bins);
      f.many_strided(x.data(), y.data(), count, step * sizeof(T), pitch * sizeof(C));
      if (x != original)
        throw std::runtime_error("strided input changed");
      for (int j = 0; j < count; j++) {
        f.execute(x.data() + j * step, reference.data());
        for (int k = 0; k < bins; k++)
          if (!close(reference[k] / T(n), y[j * pitch + k] / T(n)))
            throw std::runtime_error("strided forward");
        for (int k = bins; k < pitch; k++)
          if (y[j * pitch + k] != sentinel)
            throw std::runtime_error("output padding");
      }
      auto z = reinterpret_cast<T *>(y.data());
      b.many_strided(y.data(), z, count, pitch * sizeof(C), pitch * sizeof(C));
      for (int j = 0; j < count; j++) {
        for (int k = 0; k < n; k++)
          if (!close(z[2 * j * pitch + k], x[j * step + k]))
            throw std::runtime_error("strided inverse");
        for (int k = bins; k < pitch; k++)
          if (y[j * pitch + k] != sentinel)
            throw std::runtime_error("inverse padding");
      }
    }
  }
  for (int n : {1, 3, 4, 17, 32, 64, 100, 1023}) {
    FFT f({3, 4, n}, WTFFT_FORWARD, 1, WTFFT_R2C);
    FFT b({3, 4, n}, WTFFT_BACKWARD, 1.0 / (12 * n), WTFFT_C2R);
    std::vector<T> x(12 * n), z(12 * n);
    std::vector<C> h(12 * (n / 2 + 1));
    for (auto &v : x)
      v = rand(generator);
    f.execute(x.data(), h.data());
    b.execute(h.data(), z.data());
    if (!std::equal(x.begin(), x.end(), z.begin(), close))
      throw std::runtime_error("3D round trip");
  }
}
int main() {
  test<float>();
  test<double>();
  try {
    whatthefft::Plan<> bad(0);
    return 1;
  } catch (const std::system_error &) {
  }
}
