#pragma once
#include "packed.hpp"
#include "striped.hpp"
namespace wtfft::simd {
struct Transform {
  using QuarterMillion = Striped<4, 4, 4, 4>;
  using HalfMillion = Striped<4, 8, 4>;
  using Million = Striped<4, 8, 4, 4>;
  int n;
  std::unique_ptr<Packed> packed;
  std::unique_ptr<Direct> small;
  std::unique_ptr<QuarterMillion> quarter;
  std::unique_ptr<HalfMillion> half;
  std::unique_ptr<Million> full;
  std::unique_ptr<Matrix> big;
  explicit Transform(int length, int sign = 1, double scale = 1.0) : n(length) {
    if ((sign != 1 && sign != -1) || !std::isfinite(scale))
      throw std::invalid_argument("direction or scale");
    if (n < 16 || n > (1 << 24) || (n & (n - 1)))
      throw std::invalid_argument("length");
    if (n <= 1024)
      packed = std::make_unique<Packed>(n, sign < 0, scale);
    else if (n < (1 << 18))
      small = std::make_unique<Direct>(n);
    else if (n == (1 << 18))
      quarter = std::make_unique<QuarterMillion>(n);
    else if (n == (1 << 19))
      half = std::make_unique<HalfMillion>(n);
    else if (n == (1 << 20))
      full = std::make_unique<Million>(n);
    else
      big = std::make_unique<Matrix>(n, 512);
    if (packed)
      return;
    Direct &last = small     ? *small
                   : quarter ? quarter->row
                   : half    ? half->row
                   : full    ? full->row
                             : big->row;
    last.swap_output = sign < 0;
    last.scale = scale;
    if (small)
      small->swap_input = sign < 0;
    if (big)
      big->col.swap_input = sign < 0;
  }
  void many(const double *in, double *out, size_t count) {
    const size_t stride = 2 * n;
    for (size_t j = 0; j < count; j++)
      execute(in + j * stride, out + j * stride);
  }
  void execute(const double *in, double *out) {
    if (packed)
      packed->execute(in, out);
    else if (small)
      small->execute(in, out);
    else if (quarter)
      quarter->execute(in, out);
    else if (half)
      half->execute(in, out);
    else if (full)
      full->execute(in, out);
    else
      big->execute(in, out);
  }
};
} // namespace wtfft::simd
