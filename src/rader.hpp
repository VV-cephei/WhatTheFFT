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
