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
