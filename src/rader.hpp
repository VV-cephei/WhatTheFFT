#pragma once
#include "kernel.hpp"
#include <cstdint>
#include <vector>

namespace wtfft {
// Rader's convolution needs a prime and a smooth transform of size n-1.
inline bool rader_eligible(int n) {
  if (n < 17 || residual(n - 1) != 1)
    return false;
  for (int i = 2; i <= n / i; i++)
    if (n % i == 0)
      return false;
  return true;
}
// Choose a short direct column transform when a pair of cosine/sine
// dot products costs less than two smooth transforms and permutations.
// With no smooth convolution available, compare against Bluestein.
inline bool direct_columns(int n) {
  return n >= 17 && (n <= 59 || (n <= 109 && !rader_eligible(n)));
}
// Called on a residual with no factors <= 13. Both factors must be
// supported column lengths. Bound the permutation and twiddle workspace.
inline int column_factor(int n) {
  if (n < 17 * 17 || n > (1 << 18))
    return 0;
  for (int p = 17; p <= n / p; p += 2) {
    if (n % p != 0)
      continue;
    int q = n / p;
    if (q <= 4096 && (direct_columns(p) || rader_eligible(p)) &&
        (direct_columns(q) || rader_eligible(q)))
      return p;
    return 0;
  }
  return 0;
}

inline std::vector<int> rader_indices(int n) {
  int m = n - 1;
  std::vector<int> index(n);
  // Enumerate every nonzero index once. The final entry repeats
  // index zero so that index[m-k] visits the inverse permutation.
  index[0] = 1;
  for (int step = 2; step < n; step++) {
    int i = 1;
    for (; i <= m; i++) {
      index[i] = int(std::int64_t(index[i - 1]) * step % n);
      if (index[i] == 1)
        break;
    }
    if (i == m)
      break;
  }
  return index;
}
} // namespace wtfft
