#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Standalone host probes write optional records for compare_probes.py.
// Capture the complete output of each correctness check outside the timer.
namespace probe {
inline std::vector<int> extra_lengths() {
  std::vector<int> lengths;
  if (const char *values = std::getenv("WTFFT_LENGTHS")) {
    std::stringstream csv(values);
    std::string entry;
    while (std::getline(csv, entry, ',')) {
      int n = std::stoi(entry);
      if (n < 2 || n > 4096)
        throw std::invalid_argument("Invalid validation length");
      lengths.push_back(n);
    }
    if (lengths.empty())
      throw std::invalid_argument("Empty validation set");
  }
  return lengths;
}

template <class T> void capture(const T *x, std::size_t size) {
  if (const char *path = std::getenv("WTFFT_DUMP")) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary | std::ios::app);
    const std::uint64_t header[] = {sizeof(T), size};
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    out.write(reinterpret_cast<const char *>(x), sizeof(T) * size);
  }
}

template <class F> double median_ns(F f, int repeats = 1, int blocks = 21) {
  using Clock = std::chrono::steady_clock;
  std::vector<double> times;
  for (int k = -2; k < blocks; k++) {
    auto start = Clock::now();
    for (int i = 0; i < repeats; i++)
      f();
    auto elapsed =
        std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    if (k >= 0)
      times.push_back(elapsed / repeats);
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}
} // namespace probe
