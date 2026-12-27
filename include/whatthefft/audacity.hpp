#pragma once
#include "../whatthefft.hpp"
#include <algorithm>
#include <vector>

// Adapts Audacity's RealFFTf. FFTParam is pooled across threads, so each
// thread caches its own scratch and plans, keeping only the last size used.
namespace whatthefft::audacity {
struct Frame {
  Plan<float> forward, inverse;
  std::vector<float> tmp;
  explicit Frame(int n)
      : forward(n, -1, 1, WTFFT_R2C), inverse(n, 1, 1.0 / n, WTFFT_C2R), tmp(n + 2) {
  }
};

inline bool transform(float *data, size_t points, const int *permutation,
                      bool inverse) noexcept {
  if (points < 2 || (points & (points - 1)) || points > WTFFT_MAX_LENGTH / 2)
    return false;
  size_t n = 2 * points;
  try {
    static thread_local std::unique_ptr<Frame> frame;
    if (!frame || frame->tmp.size() != n + 2)
      frame = std::make_unique<Frame>(int(n));
    float *tmp = frame->tmp.data();
    if (inverse) {
      std::copy_n(data, n, tmp);
      tmp[n] = data[1];
      tmp[n + 1] = tmp[1] = 0;
      frame->inverse.execute(tmp, tmp);
    } else {
      frame->forward.execute(data, tmp);
      tmp[1] = tmp[n];
    }
    // Both transforms write bit-reversed pairs. The caller handles reorder.
    for (size_t i = 0; i < points; i++) {
      data[permutation[i]] = tmp[2 * i];
      data[permutation[i] + 1] = tmp[2 * i + 1];
    }
    return true;
  } catch (...) {
    // No changes to data before the last loop. The original API can retry.
    return false;
  }
}
} // namespace whatthefft::audacity
