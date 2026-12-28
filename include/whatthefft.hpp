#pragma once
#include "whatthefft.h"
#include <cerrno>
#include <complex>
#include <initializer_list>
#include <memory>
#include <system_error>
#include <type_traits>

namespace whatthefft {
template <class T = double> class Plan {
  static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>);
  static constexpr wtfft_precision precision =
      std::is_same_v<T, double> ? WTFFT_F64 : WTFFT_F32;
  std::unique_ptr<wtfft_plan, decltype(&wtfft_destroy)> p_;

  template <typename S>
  static constexpr bool sample =
      std::is_same_v<S, T> || std::is_same_v<S, std::complex<T>>;

public:
  Plan(int rank, const int *shape, int sign, double scale,
       wtfft_kind kind = WTFFT_C2C)
      : p_(wtfft_create_nd(rank, shape, kind, precision, sign, scale),
           wtfft_destroy) {
    if (!p_)
      throw std::system_error(errno, std::generic_category(), "FFT plan");
  }
  explicit Plan(int n, int sign = WTFFT_FORWARD, double scale = 1.0,
                wtfft_kind kind = WTFFT_C2C)
      : Plan(1, &n, sign, scale, kind) {}
  explicit Plan(std::initializer_list<int> shape, int sign = WTFFT_FORWARD,
                double scale = 1.0, wtfft_kind kind = WTFFT_C2C)
      : Plan(static_cast<int>(shape.size()), shape.begin(), sign, scale, kind) {}
  Plan(int n, wtfft_basis basis, int sign = WTFFT_FORWARD, double scale = 1.0,
       bool orthogonalize = false)
      : p_(wtfft_create_r2r(n, basis, precision, sign, scale, int(orthogonalize)),
           wtfft_destroy) {
    if (!p_)
      throw std::system_error(errno, std::generic_category(),
                              "real-to-real FFT plan");
  }
  Plan(int rank, const int *shape, const wtfft_basis *bases,
       int sign = WTFFT_FORWARD, double scale = 1.0, bool orthogonalize = false)
      : p_(wtfft_create_r2r_nd(rank, shape, bases, precision, sign, scale,
                               int(orthogonalize)),
           wtfft_destroy) {
    if (!p_)
      throw std::system_error(errno, std::generic_category(),
                              "real-to-real FFT plan");
  }
  wtfft_plan *get() const noexcept { return p_.get(); }
  size_t input_bytes() const noexcept { return wtfft_input_bytes(get()); }
  size_t output_bytes() const noexcept { return wtfft_output_bytes(get()); }
  size_t batch_width() const noexcept { return wtfft_batch_width(get()); }
  const char *backend() const noexcept { return wtfft_backend(get()); }
  template <class I, class O> void execute(const I *in, O *out) {
    static_assert(sample<I> && sample<O>, "wrong precision for plan");
    if (auto err = wtfft_execute(get(), in, out))
      throw std::system_error(err, std::generic_category(), "FFT buffers");
  }
  template <class I, class O> void many(const I *in, O *out, size_t count) {
    static_assert(sample<I> && sample<O>, "wrong precision for plan");
    if (auto err = wtfft_many(get(), in, out, count))
      throw std::system_error(err, std::generic_category(), "FFT batch");
  }
  template <class I, class O>
  void many_strided(const I *in, O *out, size_t count, size_t input_bytes,
                    size_t output_bytes) {
    static_assert(sample<I> && sample<O>, "wrong precision for plan");
    if (auto err =
            wtfft_many_strided(get(), in, out, count, input_bytes, output_bytes))
      throw std::system_error(err, std::generic_category(), "FFT batch strides");
  }
};
} // namespace whatthefft
