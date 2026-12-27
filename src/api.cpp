#include "mixed.hpp"
#include "real.hpp"
#include "whatthefft.h"
#include <cerrno>
#include <climits>
#include <cstring>
#include <limits>
#include <type_traits>

namespace wtfft {
template <class T> KernelPtr<T> complex_plan(int n, int sign, T scale) {
#ifdef WTFFT_HAVE_AVX2
  if (n >= 8 && has_avx2()) {
    if constexpr (std::is_same_v<T, double>) {
      if (n >= 16 && n <= WTFFT_MAX_LENGTH && !(n & (n - 1)))
        return avx2_plan(n, sign, scale);
    }
    int rest = n;
    for (int r : {2, 3, 5, 7})
      while (rest % r == 0)
        rest /= r;
    if (rest == 1 && (n % 4 == 0 || (n >= 28 && (n % 5 == 0 || n % 7 == 0))))
      return interleaved_plan(n, sign, scale);
  }
#endif
  auto factors = Mixed<T>::factors(n);
  if (n > 1 && factors.empty())
    return std::make_unique<Bluestein<T>>(n, sign, scale);
  return std::make_unique<Mixed<T>>(n, sign, scale, factors);
}
} // namespace wtfft

struct wtfft_plan {
  size_t input, output, alignment;
  virtual ~wtfft_plan() = default;
  virtual void run(const void *in, void *out) = 0;
  virtual const char *backend() const noexcept = 0;
};

namespace wtfft {
// Gather a small group of neighboring columns at once to amortize cache
// misses. Only a tile and one output column are live during the pass.
template <class T> struct Axis {
  size_t n, stride, block;
  KernelPtr<T> kernel;
  Axis(int length, size_t step, int sign)
      : n(length), stride(step),
        block(std::min(
            step,
            std::max(size_t(1), std::min(size_t(32), 65536 / (n * sizeof(T) * 2))))),
        kernel(complex_plan<T>(length, sign, T(1))) {}
  void run(T *data, size_t total, T *tile) {
    T *result = tile + 2 * n * block;
    for (size_t i = 0; i < total; i += n * stride) {
      for (size_t j = 0; j < stride; j += block) {
        size_t b = std::min(block, stride - j);
        T *p = data + 2 * (i + j);
        for (size_t k = 0; k < n; k++)
          for (size_t c = 0; c < b; c++)
            Pair<T>::load(p + 2 * (k * stride + c)).store(tile + 2 * (c * n + k));
        for (size_t c = 0; c < b; c++) {
          kernel->run(tile + 2 * c * n, result);
          for (size_t k = 0; k < n; k++)
            Pair<T>::load(result + 2 * k).store(p + 2 * (k * stride + c));
        }
      }
    }
  }
};

template <class T> struct Transform final : wtfft_plan {
  wtfft_kind kind;
  size_t rows = 1, bins, in_step, out_step;
  KernelPtr<T> last;
  std::vector<Axis<T>> axes;
  std::vector<T> tile, spectrum;

  Transform(int rank, const int *shape, wtfft_kind kind, int sign, T scale)
      : kind(kind) {
    int n = shape[rank - 1];
    bins = kind == WTFFT_C2C ? n : n / 2 + 1;
    in_step = kind == WTFFT_R2C ? n : 2 * bins;
    out_step = kind == WTFFT_C2R ? n : 2 * bins;
    if (kind == WTFFT_C2C)
      last = complex_plan<T>(n, sign, scale);
    else
      last = std::make_unique<Real<T>>(n, sign, scale);
    size_t capacity = 0;
    for (int d = rank - 2; d >= 0; --d) {
      if (shape[d] == 1)
        continue;
      axes.emplace_back(shape[d], rows * bins, sign);
      auto &axis = axes.back();
      capacity = std::max(capacity, 2 * axis.n * (axis.block + 1));
      rows *= shape[d];
    }
    input = rows * in_step * sizeof(T);
    output = rows * out_step * sizeof(T);
    alignment = alignof(T);
    tile.resize(capacity);
    if (kind == WTFFT_C2R && !axes.empty())
      spectrum.resize(rows * in_step);
  }
  const char *backend() const noexcept override {
    for (const auto &axis : axes)
      if (std::strcmp(axis.kernel->name(), last->name()) != 0)
        return "hybrid";
    return last->name();
  }
  void run(const void *src, void *dst) override {
    auto x = static_cast<const T *>(src);
    auto y = static_cast<T *>(dst);
    if (rows == 1)
      return last->run(x, y);
    if (kind == WTFFT_C2R) {
      T *z = y;
      if (x != y) {
        z = spectrum.data();
        std::copy_n(x, rows * in_step, z);
      }
      for (auto &axis : axes)
        axis.run(z, rows * bins, tile.data());
      size_t step = src == dst ? in_step : out_step;
      for (size_t i = 0; i < rows; i++)
        last->run(z + i * in_step, y + i * step);
    } else {
      size_t step = src == dst ? out_step : in_step;
      for (size_t i = 0; i < rows; i++)
        last->run(x + i * step, y + i * out_step);
      for (auto &axis : axes)
        axis.run(y, rows * bins, tile.data());
    }
  }
};
} // namespace wtfft

extern "C" {
wtfft_plan *wtfft_create_nd(int rank, const int *shape, wtfft_kind kind,
                            wtfft_precision precision, int sign,
                            double scale) noexcept {
  if (!shape || rank < 1 || rank > WTFFT_MAX_RANK ||
      (precision != WTFFT_F64 && precision != WTFFT_F32) ||
      (sign != 1 && sign != -1) ||
      !(kind == WTFFT_C2C || (kind == WTFFT_R2C && sign == -1) ||
        (kind == WTFFT_C2R && sign == 1)) ||
      !std::isfinite(scale) ||
      (precision == WTFFT_F32 &&
       std::abs(scale) > std::numeric_limits<float>::max())) {
    errno = EINVAL;
    return nullptr;
  }
  size_t total = 1;
  const auto limit =
      std::min(size_t(INT_MAX), size_t(PTRDIFF_MAX) / (2 * size_t(precision)));
  for (int i = 0; i < rank; i++) {
    if (shape[i] <= 0 || shape[i] > WTFFT_MAX_LENGTH ||
        total > limit / size_t(shape[i])) {
      errno = EINVAL;
      return nullptr;
    }
    total *= shape[i];
  }
  try {
    if (precision == WTFFT_F32)
      return new wtfft::Transform<float>(rank, shape, kind, sign, float(scale));
    return new wtfft::Transform<double>(rank, shape, kind, sign, scale);
  } catch (...) {
    errno = ENOMEM;
    return nullptr;
  }
}
wtfft_plan *wtfft_create(int n, wtfft_kind kind, wtfft_precision precision, int sign,
                         double scale) noexcept {
  return wtfft_create_nd(1, &n, kind, precision, sign, scale);
}
void wtfft_destroy(wtfft_plan *plan) noexcept {
  delete plan;
}
size_t wtfft_input_bytes(const wtfft_plan *p) noexcept {
  return p ? p->input : 0;
}
size_t wtfft_output_bytes(const wtfft_plan *p) noexcept {
  return p ? p->output : 0;
}
const char *wtfft_backend(const wtfft_plan *p) noexcept {
  return p ? p->backend() : nullptr;
}
int wtfft_many(wtfft_plan *p, const void *in, void *out, size_t count) noexcept {
  if (!p)
    return EINVAL;
  if (!count)
    return 0;
  const auto a = reinterpret_cast<std::uintptr_t>(in);
  const auto b = reinterpret_cast<std::uintptr_t>(out);
  size_t longest = std::max(p->input, p->output);
  if (!in || !out || a % p->alignment || b % p->alignment ||
      count > PTRDIFF_MAX / longest)
    return EINVAL;
  if (a != b && (a < b ? b - a < count * p->input : a - b < count * p->output))
    return EINVAL;
  auto x = static_cast<const unsigned char *>(in);
  auto y = static_cast<unsigned char *>(out);
  size_t dx = a == b ? longest : p->input, dy = a == b ? longest : p->output;
  for (size_t i = 0; i < count; ++i)
    p->run(x + i * dx, y + i * dy);
  return 0;
}
int wtfft_execute(wtfft_plan *p, const void *in, void *out) noexcept {
  return wtfft_many(p, in, out, 1);
}
}
