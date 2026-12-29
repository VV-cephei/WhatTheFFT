#include "../simd/axis.hpp"
#include "../simd/rader.hpp"
#include "columns.hpp"
namespace wtfft {
template <class T>
std::unique_ptr<RowGroup<T>> axis_plan(int n, int sign, size_t stride) {
  constexpr int L = 32 / sizeof(T);
  if (n >= 17 && n <= 4096 && stride >= L && residual(n) != 1) {
    using U = columns::Tile<T>;
    if (rader_eligible(n))
      return std::make_unique<columns::AxisGroup<T, U, columns::PrimeColumn<T, U>>>(
          n, sign);
    if (columns::supported(n))
      return std::make_unique<columns::AxisGroup<T, U, columns::Column<T, U, true>>>(
          n, sign);
    return {};
  }
  if (stride < L || n < 3 || n > 4096 || residual(n) != 1)
    return {};
  // Deep columns at a regular cache-set stride benefit from the
  // cache-line-padded transpose in the ordinary axis executor.
  if (n > 48 * L && (stride * 2 * sizeof(T)) % 2048 == 0)
    return {};
  return std::make_unique<columns::AxisGroup<T, columns::Tile<T>>>(n, sign);
}
template <class T>
std::unique_ptr<RowGroup<T>> complex_group_plan(int n, int sign, T factor) {
  constexpr int L = 32 / sizeof(T);
  if (n >= 17 && n <= 4096 && residual(n) != 1) {
    using U = columns::Tile<T>;
    if (rader_eligible(n))
      return std::make_unique<columns::BatchGroup<T, U, columns::PrimeColumn<T, U>>>(
          n, sign, factor);
    int p = residual(n);
    if (p <= 61 &&
        (p == n || (n % L && p <= (sizeof(T) == 8 ? 31 : 41)) || n / p < L))
      return std::make_unique<
          columns::BatchGroup<T, U, columns::Column<T, U, true>>>(n, sign, factor);
    return {};
  }
  // At one pair of seven-point digits the narrow double kernel
  // can pack all pairs and avoid the batch transpose.
  if (L == 4 && n < 4 * L && n % 7 == 0 && n % 2 == 0)
    return {};
  if (n >= 16 && (n % 11 == 0 || n % 13 == 0) && (L == 4 || n >= 8 * L))
    return {};
  if (n < 3 || n > 16384 || (n >= 16 && n % L == 0) || residual(n) != 1)
    return {};
  return std::make_unique<columns::BatchGroup<T, columns::Tile<T>>>(n, sign, factor);
}
template std::unique_ptr<RowGroup<double>> axis_plan(int, int, size_t);
template std::unique_ptr<RowGroup<float>> axis_plan(int, int, size_t);
template std::unique_ptr<RowGroup<double>> complex_group_plan(int, int, double);
template std::unique_ptr<RowGroup<float>> complex_group_plan(int, int, float);
} // namespace wtfft
