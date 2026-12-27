#pragma once
#include <cmath>
#include <memory>

namespace wtfft {
template <class T> struct Kernel {
  virtual ~Kernel() = default;
  virtual void run(const T *in, T *out) = 0;
  virtual const char *name() const noexcept = 0;
};
template <class T> using KernelPtr = std::unique_ptr<Kernel<T>>;

#ifdef WTFFT_HAVE_AVX2
inline bool has_avx2() noexcept {
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
template <class T> void avx2_pairs(const T *x, T *out, const T *rot, int m, T scale);
KernelPtr<double> avx2_plan(int n, int sign, double scale);
KernelPtr<float> single_plan(int n, int sign, float factor);
template <class T> KernelPtr<T> interleaved_plan(int n, int sign, T scale);
#endif
template <class T> KernelPtr<T> complex_plan(int n, int sign, T scale);

// Keep external arrays as interleaved scalars. No casts to an unrelated
// complex object type are needed, including for C and NumPy buffers.
template <class T> struct Pair {
  T r, i;
  static Pair load(const T *p) { return {p[0], p[1]}; }
  void store(T *p) const {
    p[0] = r;
    p[1] = i;
  }
  Pair conj() const { return {r, -i}; }
  Pair operator+(Pair b) const { return {r + b.r, i + b.i}; }
  Pair operator-(Pair b) const { return {r - b.r, i - b.i}; }
  Pair operator*(Pair b) const { return {r * b.r - i * b.i, r * b.i + i * b.r}; }
  Pair operator*(T x) const { return {r * x, i * x}; }
  static Pair root(int k, int n) {
    // Reduce before evaluating trig functions. Make axis intersections exact.
    k %= n;
    if (k < 0)
      k += n;
    if (k == 0)
      return {1, 0};
    if (k * 2 == n)
      return {-1, 0};
    if (k * 4 == n)
      return {0, 1};
    if (k * 4 == 3 * n)
      return {0, -1};
    double a =
        6.283185307179586476925286766559 * (double(k > n / 2 ? k - n : k) / n);
    return {T(std::cos(a)), T(std::sin(a))};
  }
};
} // namespace wtfft
