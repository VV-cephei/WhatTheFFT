#include "../simd/real.hpp"
#include "lanes.hpp"
namespace wtfft {
template <class T>
std::unique_ptr<RowGroup<T>> group_plan(int n, int sign, T factor) {
  // Bound the two scratch buffers to about 1 MiB combined. A short
  // double row that already fills complete radix-four packets can
  // use the compact kernel. Floats with an odd number of packets
  // per half transform benefit from grouping even on longer rows.
  constexpr int lanes = 32 / sizeof(T);
  if (n < 8 || n > 16384 || residual(n) > 61)
    return {};
  if (residual(n) != 1 && n != residual(n) &&
      (!(n % (2 * lanes)) || (sizeof(T) == 8 && residual(n) > 43 && n > 512)))
    return {};
  if (residual(n) == 1 && n % (2 * lanes) == 0) {
    const bool short_row =
        n <= 64 * lanes && (sizeof(T) == 4 || n % (8 * lanes) != 0);
    const bool odd_packets = sizeof(T) == 4 && n % (4 * lanes) != 0;
    if (!(n & (n - 1)) || (!short_row && !odd_packets))
      return {};
  }
  return std::make_unique<columns::GroupedReal<T, lane::Wide<T>>>(n, sign, factor);
}
template std::unique_ptr<RowGroup<double>> group_plan(int, int, double);
template std::unique_ptr<RowGroup<float>> group_plan(int, int, float);
} // namespace wtfft
