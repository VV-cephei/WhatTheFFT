#pragma once
#include "packet_ops.hpp"
#include "simd/axis.hpp"
#include "simd/rader.hpp"
#include "simd/real.hpp"
namespace wtfft::packet {
template <class T> struct Tile {
  using O = Ops<T>;
  using V = typename O::V;
  using Z = lane::Complex<T, O>;
  static constexpr int L = O::L;
  static constexpr int map(int i) { return i; }
  static inline Z exchange(Z z) { return {z.i, z.r}; }
  static Z load(const T *p) { return O::template split<Z>(p); }
  static void store(T *p, Z z) { O::join(p, z.r, z.i); }
  static void transpose(const Z *a, Z *b) {
    V r[L], i[L];
    for (int j = 0; j < L; j++) {
      r[j] = a[j].r;
      i[j] = a[j].i;
    }
    O::transpose(r);
    O::transpose(i);
    for (int j = 0; j < L; j++)
      b[j] = {r[j], i[j]};
  }
};

// Use complete groups for short, adjacent columns. For deep, cache-set
// aligned columns the padded transpose has better locality.
template <class T>
std::unique_ptr<RowGroup<T>> axis_plan(int n, int sign, size_t stride) {
  if (n < 2 || n > 4096 || stride < Ops<T>::L)
    return {};
  if (n > 48 * Ops<T>::L && stride * 2 * sizeof(T) % 2048 == 0)
    return {};
  if (n >= 17 && rader_eligible(n))
    return std::make_unique<
        columns::AxisGroup<T, Tile<T>, columns::PrimeColumn<T, Tile<T>>>>(n, sign);
  if (!columns::supported(n))
    return {};
  return std::make_unique<
      columns::AxisGroup<T, Tile<T>, columns::Column<T, Tile<T>, true>>>(n, sign);
}
// Select between grouping rows in lanes and processing contiguous packets
// inside one transform. An already vector-aligned row often saves the two
// transposes, especially when there are no 7, 11 or 13 point digits.
template <class T>
std::unique_ptr<RowGroup<T>> group_plan(int n, int sign, T scale, bool complex) {
  if (n < 3 || n > 4096)
    return {};
  if (complex) {
    if (n >= 17 && rader_eligible(n))
      return std::make_unique<
          columns::BatchGroup<T, Tile<T>, columns::PrimeColumn<T, Tile<T>>>>(n, sign,
                                                                             scale);
    if (!columns::supported(n))
      return {};
    if (n >= 16 && n % Ops<T>::L == 0 && residual(n) == 1) {
      if (sizeof(T) == 4 || (n % 7 && n % 11 && n % 13))
        return {};
    }
    return std::make_unique<
        columns::BatchGroup<T, Tile<T>, columns::Column<T, Tile<T>, true>>>(n, sign,
                                                                            scale);
  }
  if (residual(n) > 61 || (n == residual(n) && sizeof(T) == 4))
    return {};
  if (!(n & (n - 1)) && n >= Ops<T>::L * 32)
    return {};
  if (sizeof(T) == 8 && n >= 128 && n % 32 == 0 && n % 7 && n % 11 && n % 13)
    return {};
  if (sizeof(T) == 4 && n >= 512 && n % 2 && n % 7 == 0)
    return {};
  return std::make_unique<columns::GroupedReal<T, Ops<T>>>(n, sign, scale);
}
} // namespace wtfft::packet
