#pragma once
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>

namespace wtfft {
template <class T> struct Kernel {
  virtual ~Kernel() = default;
  virtual void run(const T *in, T *out) = 0;
  virtual const char *name() const noexcept = 0;
};
template <class T> using KernelPtr = std::unique_ptr<Kernel<T>>;

// The independent-row kernels process a complete vector of rows at once.
// The caller uses the ordinary one-transform kernel for any remainder.
template <class T> struct RowGroup {
  virtual ~RowGroup() = default;
  virtual size_t run(const T *input, T *output, size_t input_step,
                     size_t output_step, size_t count) = 0;
};

// Return the factor left over after the direct mixed-radix stages.
inline int residual(int n) {
  for (int r : {2, 3, 5, 7, 11, 13})
    while (n % r == 0)
      n /= r;
  return n;
}
enum class Product { plain, conjugate_input, conjugate_output };

#ifdef WTFFT_HAVE_AVX2
// A blocked convolution owns its transposed filter and scratch. The
// two lengths describe the rectangular real transform in either direction.
template <class T> struct FusedConvolution {
  virtual ~FusedConvolution() = default;
  virtual void prepare(const T *, T) = 0;
  virtual void apply(const T *, const T *, T *, bool, bool) = 0;
};
template <class T>
std::unique_ptr<FusedConvolution<T>> convolution_plan(int n, int inputs,
                                                      int outputs);

template <class T> std::unique_ptr<RowGroup<T>> group_plan(int n, int sign, T scale);
template <class T>
std::unique_ptr<RowGroup<T>> axis_plan(int n, int sign, size_t stride);
template <class T>
std::unique_ptr<RowGroup<T>> complex_group_plan(int n, int sign, T factor);
template <class T> KernelPtr<T> decimation_plan(int n, int sign, T scale);
template <class T> KernelPtr<T> split_plan(int n, int sign, T scale);
template <Product mode, class T>
void vector_product(const T *input, const T *weights, T *output, int n);
inline bool has_avx2() noexcept {
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
template <class T> void avx2_pairs(const T *x, T *out, const T *rot, int m, T scale);
template <class T> KernelPtr<T> compact_plan(int n, int sign);
template <class T> KernelPtr<T> matrix_plan(int n, int sign, T scale, bool real);
template <class T> KernelPtr<T> sixteen_plan(int sign, T scale, bool real);
KernelPtr<double> striped_real_plan(int n, double scale);
KernelPtr<double> avx2_plan(int n, int sign, double scale);
KernelPtr<float> single_plan(int n, int sign, float factor);
template <class T> KernelPtr<T> interleaved_plan(int n, int sign, T scale);
#endif
template <class T> KernelPtr<T> real_plan(int n, int sign, T scale);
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
template <Product mode, class T>
inline void scalar_product(const T *src, const T *tw, T *dst, int n) {
  for (int j = 0; j < n; j++) {
    auto x = Pair<T>::load(src + 2 * j);
    if constexpr (mode == Product::conjugate_input)
      x = x.conj();
    auto z = x * Pair<T>::load(tw + 2 * j);
    if constexpr (mode == Product::conjugate_output)
      z = z.conj();
    z.store(dst + 2 * j);
  }
}
template <Product mode, class T>
void pointwise(const T *src, const T *tw, T *dst, int n) {
#ifdef WTFFT_HAVE_AVX2
  if (has_avx2())
    return vector_product<mode>(src, tw, dst, n);
#endif
  scalar_product<mode>(src, tw, dst, n);
}
} // namespace wtfft
