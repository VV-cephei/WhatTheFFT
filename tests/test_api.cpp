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
  for (auto basis : {WTFFT_DCT_I, WTFFT_DCT_II, WTFFT_DCT_III, WTFFT_DCT_IV,
                     WTFFT_DST_I, WTFFT_DST_II, WTFFT_DST_III, WTFFT_DST_IV})
    for (bool ortho : {false, true})
      for (int n : {1, 2, 3, 8, 27, 32, 73, 128, 255, 631, 1920}) {
        if (basis == WTFFT_DCT_I && n == 1)
          continue;
        int length = 2 * n + (basis == WTFFT_DCT_I   ? -2
                              : basis == WTFFT_DST_I ? 2
                                                     : 0);
        FFT f(n, basis, WTFFT_FORWARD, 1, ortho);
        FFT b(n, basis, WTFFT_BACKWARD, 1.0 / length, ortho);
        constexpr int rows = 4;
        int pitch = n + 3;
        std::vector<T> x(rows * pitch), y(rows * pitch, T(71));
        for (auto &v : x)
          v = rand(generator);
        auto copy = x;
        f.many_strided(x.data(), y.data(), rows, pitch * sizeof(T),
                       pitch * sizeof(T));
        if (x != copy)
          throw std::runtime_error("real-to-real modified input");
        b.many_strided(y.data(), y.data(), rows, pitch * sizeof(T),
                       pitch * sizeof(T));
        for (int j = 0; j < rows; j++) {
          for (int k = 0; k < pitch; k++)
            if (!close(y[j * pitch + k], k < n ? x[j * pitch + k] : T(71)))
              throw std::runtime_error("strided cosine or sine transform");
        }
        f.many(x.data(), x.data(), rows);
        b.many(x.data(), x.data(), rows);
        if (!std::equal(x.begin(), x.end(), copy.begin(), close))
          throw std::runtime_error("cosine or sine in-place round trip");
      }
  // Each dimension can use a different basis. Exercise tiny and
  // FFT-backed rows in a single plan with independent batch strides.
  for (bool ortho : {false, true}) {
    const int shape[] = {5, 17, 8};
    const wtfft_basis bases[] = {WTFFT_DST_I, WTFFT_DCT_IV, WTFFT_DCT_III};
    constexpr int count = 5 * 17 * 8, pitch = count + 7, batches = 3;
    FFT forward(3, shape, bases, WTFFT_FORWARD, 0.5, ortho);
    FFT inverse(3, shape, bases, WTFFT_BACKWARD, 2.0 / (12 * 34 * 16), ortho);
    if (forward.input_bytes() != count * sizeof(T) ||
        inverse.output_bytes() != count * sizeof(T))
      throw std::runtime_error("real-to-real shape");
    std::vector<T> x(pitch * batches, T(5)), y = x;
    for (int row = 0; row < batches; ++row)
      for (int i = 0; i < count; ++i)
        x[row * pitch + i] = rand(generator);
    auto original = x;
    forward.many_strided(x.data(), y.data(), batches, pitch * sizeof(T),
                         pitch * sizeof(T));
    if (x != original)
      throw std::runtime_error("real-to-real input changed");
    inverse.many_strided(y.data(), y.data(), batches, pitch * sizeof(T),
                         pitch * sizeof(T));
    if (!std::equal(x.begin(), x.end(), y.begin(), close))
      throw std::runtime_error("mixed-basis round trip");
    forward.execute(x.data(), x.data());
    inverse.execute(x.data(), x.data());
    if (!std::equal(x.begin(), x.end(), original.begin(), close))
      throw std::runtime_error("mixed-basis in place");
  }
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
  // The Hermitian pair reverses the signs of the usual real transforms.
  // Include both full SIMD groups and a tail in a strided in-place batch.
  for (int n : {1, 3, 16, 45, 70, 143, 315, 480, 978}) {
    FFT ih(n, WTFFT_BACKWARD, 1.0 / n, WTFFT_R2H);
    FFT h(n, WTFFT_FORWARD, 1, WTFFT_H2R);
    const int bins = n / 2 + 1, pitch = bins + 3, count = 17;
    std::vector<T> x(count * n);
    for (auto &v : x)
      v = rand(generator);
    const C sentinel(-13, 23);
    std::vector<C> z(count * pitch, sentinel);
    ih.many_strided(x.data(), z.data(), count, n * sizeof(T), pitch * sizeof(C));
    h.many_strided(z.data(), z.data(), count, pitch * sizeof(C), pitch * sizeof(C));
    for (int j = 0; j < count; j++) {
      const T *row = reinterpret_cast<const T *>(z.data() + j * pitch);
      if (!std::equal(row, row + n, x.data() + j * n, close))
        throw std::runtime_error("Hermitian round trip");
      for (int k = bins; k < pitch; k++)
        if (z[j * pitch + k] != sentinel)
          throw std::runtime_error("Hermitian output padding");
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
