#pragma once
#include "columns.hpp"

namespace wtfft::columns {
// With one extra factor of two, finish the last radix-four and radix-two
// stages in registers. Both groups of four read the preceding pass once.
// No intermediate output or separate twiddle pass is needed.
template <int H, bool Swap, bool Scale, class T>
inline __attribute__((always_inline)) void final8(const lane::Complex<T> *x, T *y,
                                                  const lane::Complex<T> *w,
                                                  typename Tile<T>::V factor) {
  using U = Tile<T>;
  using Z = typename U::Z;
  using O = typename U::O;
  constexpr int L = U::L;
  const auto c = O::splat(T(0.7071067811865475244));
  for (int i = 0; i < H; ++i) {
    auto input = [&](int k) { return U::mul(x[i + k * H], w[7 * i + k - 1]); };
    Z a[] = {x[i], input(2), input(4), input(6)};
    lane::dft<4>(a);
    Z b[] = {input(1), input(3), input(5), input(7)};
    lane::dft<4>(b);
    b[1] = {b[1].r - b[1].i, b[1].r + b[1].i};
    b[2] = {-b[2].i, b[2].r};
    b[3] = {-b[3].r - b[3].i, b[3].r - b[3].i};
    Z out[8];
    for (int k = 0; k < 4; k++) {
      if (k % 2) {
        out[k] = {O::madd(b[k].r, c, a[k].r), O::madd(b[k].i, c, a[k].i)};
        out[k + 4] = {O::madd(b[k].r, -c, a[k].r), O::madd(b[k].i, -c, a[k].i)};
      } else {
        out[k] = a[k] + b[k];
        out[k + 4] = a[k] - b[k];
      }
    }
    for (int k = 0; k < 8; k++) {
      auto z = out[k];
      if constexpr (Scale)
        z = {z.r * factor, z.i * factor};
      U::store(y + 2 * L * (i + H * k), Swap ? U::exchange(z) : z);
    }
  }
}
} // namespace wtfft::columns
