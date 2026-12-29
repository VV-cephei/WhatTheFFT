#include "convolution.hpp"
#include "mixed.hpp"
#if !defined(WTFFT_NO_SIMD128) && (defined(__GNUC__) || defined(__clang__)) &&      \
    !defined(_MSC_VER) &&                                                           \
    (defined(__SSE2__) || defined(__ARM_NEON) || defined(__wasm_simd128__))
#define WTFFT_HAVE_SIMD128 1
#include "packet.hpp"
#include "packet_group.hpp"
#endif
#include "r2r.hpp"
#include "real.hpp"
#include "whatthefft.h"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>
#include <limits>
#include <type_traits>

// Keep the batch loops and multidimensional traversal out of the small
// single-transform entry point, including their register saves and restores.
#if defined(__GNUC__) || defined(__clang__)
#define WTFFT_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define WTFFT_NOINLINE __declspec(noinline)
#else
#define WTFFT_NOINLINE
#endif

namespace wtfft {
template <class T> KernelPtr<T> complex_plan(int n, int sign, T scale) {
#ifdef WTFFT_HAVE_AVX2
  if (n >= 8 && has_avx2()) {
    if (n == 16)
      return sixteen_plan(sign, scale, false);
    if (n >= (1 << 18))
      if (auto kernel = matrix_plan(n, sign, scale, false))
        return kernel;
    if constexpr (std::is_same_v<T, double>) {
      if (n >= 16 && n <= WTFFT_MAX_LENGTH && !(n & (n - 1)))
        return avx2_plan(n, sign, scale);
    } else if (n >= 32 && n <= 65536 && !(n & (n - 1))) {
      return single_plan(n, sign, scale);
    }
    if (n <= 512 && scale == T(1))
      if (auto kernel = compact_plan<T>(n, sign))
        return kernel;
    if (auto kernel = interleaved_plan(n, sign, scale))
      return kernel;
  }
#endif
#ifdef WTFFT_HAVE_SIMD128
  if (auto result = packet_plan(n, sign, scale))
    return result;
#endif
  auto factors = Mixed<T>::factors(n);
  if (n > 1 && factors.empty() && Rader<T>::available(n))
    return std::make_unique<Rader<T>>(n, sign, scale);
  if (n > 1 && factors.empty())
    return std::make_unique<Bluestein<T>>(n, sign, scale);
  return std::make_unique<Mixed<T>>(n, sign, scale, factors);
}
template <class T> KernelPtr<T> real_plan(int n, int sign, T scale) {
#ifdef WTFFT_HAVE_AVX2
  if (has_avx2()) {
    if (n == 16)
      return sixteen_plan(sign, scale, true);
    if (sign < 0 && n >= (1 << 19)) {
      if constexpr (std::is_same_v<T, double>)
        if (!(n & (n - 1)))
          return striped_real_plan(n, scale);
      if (auto kernel = matrix_plan(n, sign, scale, true))
        return kernel;
    }
    if (auto p = decimation_plan<T>(n, sign, scale))
      return p;
  }
#endif
#ifdef WTFFT_HAVE_SIMD128
#ifdef WTFFT_HAVE_AVX2
  if (!has_avx2())
#endif
    if (auto p = packet_real<T>(n, sign, scale))
      return p;
#endif
  if ((n & 1) && n >= 17 && n == residual(n) && !Rader<T>::available(n)) {
#ifdef WTFFT_HAVE_AVX2
    if (has_avx2() && column_factor(n))
      return std::make_unique<Real<T>>(n, sign, scale);
#endif
    return std::make_unique<Bluestein<T>>(n, sign, scale, true);
  }
  return std::make_unique<Real<T>>(n, sign, scale);
}
template KernelPtr<float> real_plan(int, int, float);
template KernelPtr<double> real_plan(int, int, double);
} // namespace wtfft

struct wtfft_plan {
  size_t input, output, alignment_mask, max_count;
  size_t batch_width = 1;
  virtual ~wtfft_plan() = default;
  virtual void run(const void *in, void *out) = 0;
  virtual size_t group(const void *in, void *out, size_t dx, size_t dy,
                       size_t count) = 0;
  virtual const char *backend() const noexcept = 0;
};

namespace wtfft {
// Traverse both sides of the transpose in groups of adjacent columns.
// Offset successive scratch rows by a cache line to avoid set conflicts
// for power-of-two lengths. The complex kernels allow exact in-place use.
template <class T> struct Axis {
  size_t n, stride, block, pitch;
  KernelPtr<T> kernel;
  std::unique_ptr<RowGroup<T>> columns;
  Axis(int length, size_t step, int sign)
      : n(length), stride(step),
        block(std::min(step, std::clamp(size_t(131072) / (2 * n * sizeof(T)),
                                        size_t(1), size_t(16)))),
        pitch(n + 64 / (2 * sizeof(T))),
        kernel(complex_plan<T>(length, sign, T(1))) {
#ifdef WTFFT_HAVE_AVX2
    if (has_avx2())
      columns = axis_plan<T>(length, sign, stride);
#endif
#ifdef WTFFT_HAVE_SIMD128
#ifdef WTFFT_HAVE_AVX2
    if (!has_avx2())
#endif
      columns = packet::axis_plan<T>(length, sign, stride);
#endif
  }
  size_t capacity() const { return 2 * block * pitch; }
  void run(const T *input, T *output, size_t total, T *tile) {
    for (size_t i = 0; i < total; i += n * stride) {
      size_t done = columns ? columns->run(input + 2 * i, output + 2 * i, 2 * stride,
                                           2 * stride, stride)
                            : 0;
      for (size_t j = done; j < stride; j += block) {
        size_t b = std::min(block, stride - j);
        const T *p = input + 2 * (i + j);
        T *q = output + 2 * (i + j);
        for (size_t k = 0; k < n; k++)
          for (size_t c = 0; c < b; c++)
            Pair<T>::load(p + 2 * (k * stride + c))
                .store(tile + 2 * (c * pitch + k));
        for (size_t c = 0; c < b; c++) {
          auto *col = tile + 2 * c * pitch;
          kernel->run(col, col);
        }
        for (size_t k = 0; k < n; k++)
          for (size_t c = 0; c < b; c++)
            Pair<T>::load(tile + 2 * (c * pitch + k))
                .store(q + 2 * (k * stride + c));
      }
    }
  }
};

template <class T> struct Transform : wtfft_plan {
  wtfft_kind kind;
  size_t rows = 1, bins, in_step, out_step;
  KernelPtr<T> last;
  std::unique_ptr<RowGroup<T>> grouped;
  size_t group(const void *in, void *out, size_t dx, size_t dy,
               size_t count) override {
    if (rows != 1 || !grouped)
      return 0;
    return grouped->run(static_cast<const T *>(in), static_cast<T *>(out),
                        dx / sizeof(T), dy / sizeof(T), count);
  }
  std::vector<Axis<T>> axes;
  std::vector<T> tile, spectrum;

  Transform(int rank, const int *shape, wtfft_kind kind, int sign, T scale)
      : kind(kind) {
    int n = shape[rank - 1];
    bins = kind == WTFFT_C2C ? n : n / 2 + 1;
    in_step = kind == WTFFT_R2C ? n : 2 * bins;
    out_step = kind == WTFFT_C2R ? n : 2 * bins;
    // The real row kernels have fixed directions. A Hermitian plan can
    // choose a different sign for the outer complex axes.
    int row_sign = kind == WTFFT_C2R ? 1 : kind == WTFFT_R2C ? -1 : sign;
    last = kind == WTFFT_C2C ? complex_plan(n, sign, scale)
                             : real_plan(n, row_sign, scale);
#ifdef WTFFT_HAVE_AVX2
    if (has_avx2())
      grouped = kind == WTFFT_C2C ? complex_group_plan(n, sign, scale)
                                  : group_plan(n, row_sign, scale);
#endif
    size_t width = 32 / sizeof(T);
#ifdef WTFFT_HAVE_SIMD128
#ifdef WTFFT_HAVE_AVX2
    if (!has_avx2())
#endif
    {
      width = 16 / sizeof(T);
      grouped = packet::group_plan(n, row_sign, scale, kind == WTFFT_C2C);
    }
#endif
    size_t capacity = 0;
    for (int d = rank - 2; d >= 0; --d) {
      if (shape[d] == 1)
        continue;
      axes.emplace_back(shape[d], rows * bins, sign);
      auto &axis = axes.back();
      capacity = std::max(capacity, axis.capacity());
      rows *= shape[d];
    }
    // A row-only transform may arrive as (1,n) or (1,1,n). Those
    // singleton axes leave the input layout and group width unchanged.
    if (grouped && rows == 1)
      batch_width = width;
    input = rows * in_step * sizeof(T);
    output = rows * out_step * sizeof(T);
    // The alignment of an object type is a power of two. Keep division
    // out of the repeated execution path, especially for small FFTs.
    alignment_mask = alignof(T) - 1;
    max_count = PTRDIFF_MAX / std::max(input, output);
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
    run_axes(x, y);
  }
  WTFFT_NOINLINE void run_axes(const T *x, T *y) {
    const bool inplace = x == y;
    if (kind == WTFFT_C2R) {
      // Gather directly from the caller on the first pass. Writing to
      // separate storage preserves the input without a full-array copy.
      T *z = inplace ? y : spectrum.data();
      for (auto &axis : axes) {
        axis.run(x, z, rows * bins, tile.data());
        x = z;
      }
      size_t step = inplace ? in_step : out_step;
      size_t done = grouped ? grouped->run(z, y, in_step, step, rows) : 0;
      for (size_t i = done; i < rows; i++)
        last->run(z + i * in_step, y + i * step);
    } else {
      size_t step = inplace ? out_step : in_step;
      size_t done = grouped ? grouped->run(x, y, step, out_step, rows) : 0;
      for (size_t i = done; i < rows; i++)
        last->run(x + i * step, y + i * out_step);
      for (auto &axis : axes)
        axis.run(y, y, rows * bins, tile.data());
    }
  }
};

// H2R takes the negative sign on every outer axis. Reversing only the
// last real axis changes the row kernel's sign without copying its input.
// R2H on a real signal is the conjugate of its ordinary forward spectrum.
template <class T> struct Hermitian final : Transform<T> {
  Hermitian(int rank, const int *shape, wtfft_kind kind, T scale)
      : Transform<T>(rank, shape, kind == WTFFT_H2R ? WTFFT_C2R : WTFFT_R2C,
                     WTFFT_FORWARD, scale) {}
  void finish(T *out, size_t step, size_t count) const {
    for (size_t i = 0; i < count; i++) {
      T *row = out + i * step;
      if (this->kind == WTFFT_C2R)
        std::reverse(row + 1, row + this->out_step);
      else
        for (size_t j = 1; j < this->out_step; j += 2)
          row[j] = -row[j];
    }
  }
  void run(const void *in, void *out) override {
    Transform<T>::run(in, out);
    const auto step =
        in == out ? std::max(this->in_step, this->out_step) : this->out_step;
    finish(static_cast<T *>(out), step, this->rows);
  }
  size_t group(const void *in, void *out, size_t dx, size_t dy,
               size_t count) override {
    auto done = Transform<T>::group(in, out, dx, dy, count);
    finish(static_cast<T *>(out), dy / sizeof(T), done);
    return done;
  }
};
template <class T> struct RealToReal final : wtfft_plan {
  struct Axis {
    size_t step, length;
    Trig<T> kernel;
    Axis(size_t step, int n, wtfft_basis basis, int sign, T scale, bool ortho)
        : step(step), length(n), kernel(n, basis, sign, scale, ortho) {}
  };
  std::vector<Axis> axes;
  size_t total = 1;
  RealToReal(int rank, const int *shape, const wtfft_basis *bases, int sign, T scale,
             bool ortho) {
    axes.reserve(rank);
    for (int d = rank - 1; d >= 0; d--) {
      axes.emplace_back(total, shape[d], bases[d], sign, d == 0 ? scale : T(1),
                        ortho);
      total *= shape[d];
    }
    if (rank == 1)
      batch_width = axes.front().kernel.lanes();
    input = output = total * sizeof(T);
    alignment_mask = alignof(T) - 1;
    max_count = PTRDIFF_MAX / input;
  }
  void run(const void *in, void *out) override {
    auto x = static_cast<const T *>(in);
    auto y = static_cast<T *>(out);
    // Read the first axis from the input. Every subsequent transform
    // gathers its line into the kernel workspace before overwriting it.
    for (auto &axis : axes) {
      if (axis.step == 1) {
        auto done =
            axis.kernel.grouped(x, y, axis.length, axis.length, total / axis.length);
        for (size_t j = done * axis.length; j < total; j += axis.length)
          axis.kernel.run(x + j, y + j);
      } else {
        for (size_t j = 0; j < total; j += axis.step * axis.length) {
          auto done = axis.kernel.template grouped<true>(x + j, y + j, 1, 1,
                                                         axis.step, axis.step);
          for (size_t k = j + done; k < j + axis.step; k++)
            axis.kernel.strided(x + k, y + k, axis.step);
        }
      }
      x = y;
    }
  }
  size_t group(const void *x, void *y, size_t sx, size_t sy, size_t count) override {
    return axes.front().kernel.grouped(static_cast<const T *>(x),
                                       static_cast<T *>(y), sx / sizeof(T),
                                       sy / sizeof(T), count);
  }
  const char *backend() const noexcept override {
    return axes.front().kernel.name();
  }
};
template <class T>
wtfft_plan *make_plan(int rank, const int *shape, wtfft_kind kind, int sign,
                      T scale) {
  if (kind == WTFFT_H2R || kind == WTFFT_R2H)
    return new Hermitian<T>(rank, shape, kind, scale);
  return new Transform<T>(rank, shape, kind, sign, scale);
}
} // namespace wtfft

extern "C" {
wtfft_plan *wtfft_create_r2r(int n, wtfft_basis basis, wtfft_precision precision,
                             int sign, double scale, int orthogonalize) noexcept {
  return wtfft_create_r2r_nd(1, &n, &basis, precision, sign, scale, orthogonalize);
}

wtfft_plan *wtfft_create_r2r_nd(int rank, const int *shape, const wtfft_basis *bases,
                                wtfft_precision precision, int sign, double scale,
                                int orthogonalize) noexcept {
  if (!shape || !bases || rank < 1 || rank > WTFFT_MAX_RANK ||
      (precision != WTFFT_F32 && precision != WTFFT_F64) ||
      (sign != WTFFT_FORWARD && sign != WTFFT_BACKWARD) ||
      (orthogonalize != 0 && orthogonalize != 1) || !std::isfinite(scale) ||
      (precision == WTFFT_F32 &&
       std::abs(scale) > std::numeric_limits<float>::max())) {
    errno = EINVAL;
    return nullptr;
  }
  size_t total = 1;
  size_t limit = std::min(size_t(INT_MAX), size_t(PTRDIFF_MAX) / size_t(precision));
  for (int d = 0; d < rank; d++) {
    int n = shape[d];
    auto basis = bases[d];
    if (n < 1 || n > WTFFT_MAX_LENGTH || total > limit / size_t(n) ||
        basis < WTFFT_DCT_I || basis > WTFFT_DST_IV ||
        (n == 1 && basis == WTFFT_DCT_I) ||
        wtfft::trig_length(n, wtfft::trig_type(basis, sign), basis >= WTFFT_DST_I) >
            WTFFT_MAX_LENGTH) {
      errno = EINVAL;
      return nullptr;
    }
    total *= n;
  }
  try {
    if (precision == WTFFT_F32)
      return new wtfft::RealToReal<float>(rank, shape, bases, sign, float(scale),
                                          orthogonalize != 0);
    return new wtfft::RealToReal<double>(rank, shape, bases, sign, scale,
                                         orthogonalize != 0);
  } catch (...) {
    errno = ENOMEM;
    return nullptr;
  }
}

wtfft_plan *wtfft_create_nd(int rank, const int *shape, wtfft_kind kind,
                            wtfft_precision precision, int sign,
                            double scale) noexcept {
  if (!shape || rank < 1 || rank > WTFFT_MAX_RANK ||
      (precision != WTFFT_F64 && precision != WTFFT_F32) ||
      (sign != 1 && sign != -1) ||
      !(kind == WTFFT_C2C ||
        ((kind == WTFFT_R2C || kind == WTFFT_H2R) && sign == -1) ||
        ((kind == WTFFT_C2R || kind == WTFFT_R2H) && sign == 1)) ||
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
      return wtfft::make_plan<float>(rank, shape, kind, sign, float(scale));
    return wtfft::make_plan<double>(rank, shape, kind, sign, scale);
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
size_t wtfft_batch_width(const wtfft_plan *p) noexcept {
  return p ? p->batch_width : 0;
}
const char *wtfft_backend(const wtfft_plan *p) noexcept {
  return p ? p->backend() : nullptr;
}
static WTFFT_NOINLINE int execute_batch(wtfft_plan *p, const void *in, void *out,
                                        size_t count, size_t dx,
                                        size_t dy) noexcept {
  auto x = static_cast<const unsigned char *>(in);
  auto y = static_cast<unsigned char *>(out);
  const auto done = p->batch_width > 1 && count >= p->batch_width
                        ? p->group(in, out, dx, dy, count)
                        : 0;
  for (size_t i = done; i < count; ++i)
    p->run(x + i * dx, y + i * dy);
  return 0;
}
int wtfft_many(wtfft_plan *p, const void *in, void *out, size_t count) noexcept {
  if (!p)
    return EINVAL;
  if (!count)
    return 0;
  const auto a = reinterpret_cast<std::uintptr_t>(in);
  const auto b = reinterpret_cast<std::uintptr_t>(out);
  if (!in || !out || ((a | b) & p->alignment_mask) || count > p->max_count)
    return EINVAL;
  if (a != b && (a < b ? b - a < count * p->input : a - b < count * p->output))
    return EINVAL;
  if (count == 1) {
    p->run(in, out);
    return 0;
  }
  const size_t longest = std::max(p->input, p->output);
  return execute_batch(p, in, out, count, a == b ? longest : p->input,
                       a == b ? longest : p->output);
}
int wtfft_many_strided(wtfft_plan *p, const void *in, void *out, size_t count,
                       size_t dx, size_t dy) noexcept {
  if (count < 2)
    return wtfft_many(p, in, out, count);
  if (!p || !in || !out)
    return EINVAL;
  const auto a = reinterpret_cast<std::uintptr_t>(in);
  const auto b = reinterpret_cast<std::uintptr_t>(out);
  if (((a | b | dx | dy) & p->alignment_mask) || dy < p->output ||
      (a == b && (dx != dy || dx < p->input)))
    return EINVAL;
  // Check the bounding spans before forming any offset. A zero input
  // distance broadcasts one read-only frame to an entire output batch.
  if (dx > (PTRDIFF_MAX - p->input) / (count - 1) ||
      dy > (PTRDIFF_MAX - p->output) / (count - 1))
    return EINVAL;
  if ((a < b && b - a < (count - 1) * dx + p->input) ||
      (b < a && a - b < (count - 1) * dy + p->output))
    return EINVAL;
  return execute_batch(p, in, out, count, dx, dy);
}
int wtfft_execute(wtfft_plan *p, const void *in, void *out) noexcept {
  return wtfft_many(p, in, out, 1);
}
}
