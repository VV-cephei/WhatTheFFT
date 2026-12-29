#pragma once
#include "kernel.hpp"
#include "whatthefft.h"
#include <vector>

namespace wtfft {

// Types II and III are transposes up to the endpoint weights. An inverse
// exchanges them. Types I and IV are their own inverses up to scaling.
inline int trig_type(wtfft_basis basis, int sign) {
  int type = (int(basis) - 1) % 4 + 1;
  return sign > 0 && (type == 2 || type == 3) ? 5 - type : type;
}

inline int trig_length(int n, int type, bool sine) {
  if (type == 1)
    return sine ? 2 * (n + 1) : 2 * (n - 1);
  if (type == 4)
    return n % 2 ? n : n / 2;
  return n;
}

template <class T> class Trig final : public Kernel<T> {
  using P = Pair<T>;
  int n, type;
  bool sine;
  T scale, edge;
  KernelPtr<T> fft;
  std::vector<T> input, output;
  std::unique_ptr<RowGroup<T>> group;
  size_t pitch = 1, width = 1;
  std::vector<P> phase;
  std::vector<T> matrix;

  template <class Row> void pack_first(Row x, T *work) const {
    if (sine) {
      work[0] = work[n + 1] = 0;
      for (int j = 0; j < n; j++) {
        work[j + 1] = x[j];
        work[2 * n + 1 - j] = -x[j];
      }
    } else {
      work[0] = x[0] * edge;
      work[n - 1] = x[n - 1] * edge;
      for (int j = 1; j < n - 1; j++)
        work[j] = work[2 * n - 2 - j] = x[j];
    }
  }
  template <class Row> void unpack_first(const T *buf, Row y) const {
    if (sine) {
      for (int k = 0; k < n; k++)
        y[k] = -buf[2 * k + 3] * scale;
    } else {
      for (int k = 0; k < n; k++)
        y[k] = buf[2 * k] * scale;
      y[0] /= edge;
      y[n - 1] /= edge;
    }
  }
  // Reorder even samples followed by reversed odd samples. A phase
  // rotation of each positive bin supplies both real output coefficients.
  // Alternating input signs and reversing the output gives DST-II.
  template <bool Sine, class Row> void pack_second(Row x, T *work) const {
    for (int j = 0; j < n / 2; j++) {
      work[j] = x[2 * j];
      work[n - 1 - j] = Sine ? -x[2 * j + 1] : x[2 * j + 1];
    }
    if (n % 2)
      work[n / 2] = x[n - 1];
  }
  template <bool Sine, class Row> void unpack_second(const T *buf, Row y) const {
    y[Sine ? n - 1 : 0] = T(2) * buf[0] * scale / edge;
    for (int k = 1; k <= (n - 1) / 2; k++) {
      auto z = P::load(buf + 2 * k) * phase[k].conj();
      y[Sine ? n - 1 - k : k] = T(2) * z.r * scale;
      y[Sine ? k - 1 : n - k] = -T(2) * z.i * scale;
    }
    if (n % 2 == 0)
      y[Sine ? n / 2 - 1 : n / 2] = std::sqrt(T(2)) * buf[n] * scale;
  }
  template <bool Sine, class Row> void pack_third(Row x, T *work) const {
    work[0] = x[Sine ? n - 1 : 0] * edge;
    work[1] = 0;
    for (int k = 1; k <= (n - 1) / 2; k++) {
      P z{x[Sine ? n - 1 - k : k], -x[Sine ? k - 1 : n - k]};
      (z * phase[k]).store(work + 2 * k);
    }
    if (n % 2 == 0) {
      work[n] = std::sqrt(T(2)) * x[Sine ? n / 2 - 1 : n / 2];
      work[n + 1] = 0;
    }
  }
  template <bool Sine, class Row> void unpack_third(const T *buf, Row y) const {
    for (int j = 0; j < n / 2; j++) {
      y[2 * j] = buf[j] * scale;
      y[2 * j + 1] = buf[n - 1 - j] * (Sine ? -scale : scale);
    }
    if (n % 2)
      y[n - 1] = buf[n / 2] * scale;
  }
  template <bool Sine, class Row> void pack_fourth(Row x, T *work) const {
    if (n % 2) {
      const int h = n / 2;
      const T t = h % 2 ? T(-1) : T(1);
      // Centre both indices on h. For u = j-h and v = k-h the angle
      // is pi*(n/4 + (u+v)/2 + uv/n). Absorb the quarter turns into
      // signed permutations: the remaining phase is 2*pi*w(u)*w(v)/2n,
      // with w(u)=(-1)^u*u and division by two taken modulo odd n.
      // Each positive RFFT bin supplies a pair of sums/differences.
      work[0] = Sine ? t * x[h] : x[h];
      for (int j = 1; j <= h; ++j) {
        T a = (j & 2) ? T(-1) : T(1);
        if (j % 2) {
          a *= Sine ? T(-1) : t;
          work[j] = a * x[h - j];
          work[n - j] = -a * x[h + j];
        } else {
          a *= Sine ? t : T(1);
          work[j] = a * x[h + j];
          work[n - j] = a * x[h - j];
        }
      }
    } else {
      // For N even, pair samples 2j and N-1-2j. Frequencies 2k and
      // N-1-2k are the two components of one rotated complex FFT bin.
      for (int j = 0; j < n / 2; j++) {
        P z{x[2 * j], Sine ? x[n - 1 - 2 * j] : -x[n - 1 - 2 * j]};
        (z * phase[j]).store(work + 2 * j);
      }
    }
  }
  template <bool Sine, class Row> void unpack_fourth(const T *buf, Row y) const {
    if (n % 2) {
      const int h = n / 2;
      const T t = h % 2 ? T(-1) : T(1);
      const T factor = ((n + 1) & 4 ? -scale : scale) * std::sqrt(T(2));
      y[h] = factor * buf[0];
      for (int k = 1; k <= h; ++k) {
        bool reflected = 2 * k > h;
        int v = reflected ? n - 2 * k : 2 * k;
        T a = k % 2 ? -factor : factor;
        T r = buf[2 * k], i = t * buf[2 * k + 1];
        y[Sine ? h + v : h - v] = a * (r - i);
        y[Sine ? h - v : h + v] = (reflected ? -a : a) * (r + i);
      }
    } else {
      for (int k = 0; k < n / 2; k++) {
        auto z = P::load(buf + 2 * k) * phase[n / 2 + k];
        y[Sine ? n - 1 - 2 * k : 2 * k] = T(2) * z.r * scale;
        y[Sine ? 2 * k : n - 1 - 2 * k] = T(2) * z.i * scale;
      }
    }
  }

public:
  Trig(int n, wtfft_basis basis, int sign, T scale, bool orthogonalize)
      : n(n), type(trig_type(basis, sign)), sine(basis >= WTFFT_DST_I), scale(scale),
        edge(orthogonalize ? std::sqrt(T(2)) : T(1)) {
    int m = trig_length(n, type, sine);
    bool half = type == 4 && n % 2 == 0;
    fft = half ? complex_plan<T>(m, 1, T(1))
               : real_plan<T>(m, type == 3 ? 1 : -1, T(1));
    int size = half ? n : m + 2;
    if (n > 16) {
#ifdef WTFFT_HAVE_AVX2
      if (has_avx2()) {
        group = half ? complex_group_plan(m, 1, T(1))
                     : group_plan(m, type == 3 ? 1 : -1, T(1));
        if (group)
          width = 32 / sizeof(T);
      }
#endif
#ifdef WTFFT_HAVE_SIMD128
#ifdef WTFFT_HAVE_AVX2
      if (!has_avx2())
#endif
      {
        group = packet::group_plan(m, half || type == 3 ? 1 : -1, T(1), half);
        if (group)
          width = 16 / sizeof(T);
      }
#endif
    }
    pitch = size;
    input.resize(width * pitch);
    output.resize(width * pitch);
    if (type == 2 || type == 3) {
      phase.resize(n / 2 + 1);
      for (int j = 1; j <= n / 2; j++)
        phase[j] = P::root(j, 4 * n);
    } else if (half) {
      phase.resize(n);
      for (int j = 0; j < n / 2; j++) {
        phase[j] = P::root(j, 2 * n);
        phase[n / 2 + j] = P::root(4 * j + 1, 8 * n);
      }
    }
    // For small tiles, amortize the basis construction over the plan.
    // Applying the transform to impulses keeps the endpoint conventions
    // identical to the FFT reduction. Pad to a fixed vector width.
    if (n <= 16) {
      int width = n <= 8 ? 8 : 16;
      matrix.resize(n * width);
      std::vector<T> impulse(n);
      for (int j = 0; j < n; j++) {
        impulse[j] = 1;
        reduce(impulse.data(), matrix.data() + j * width);
        impulse[j] = 0;
      }
    }
  }
  template <typename Value> struct Row {
    Value *data;
    size_t step;
    Value &operator[](size_t i) const { return data[i * step]; }
  };
  void run(const T *x, T *y) override { transform(x, y); }
  void strided(const T *x, T *y, size_t step) {
    transform(Row<const T>{x, step}, Row<T>{y, step});
  }
  template <int Width, class In, class Out> void small(In x, Out y) const {
    T sums[Width] = {};
    for (int j = 0; j < n; j++) {
      T value = x[j];
      for (int k = 0; k < Width; k++)
        sums[k] += value * matrix[j * Width + k];
    }
    for (int k = 0; k < n; k++)
      y[k] = sums[k];
  }
  template <class In, class Out> void transform(In x, Out y) {
    if (n <= 8)
      return small<8>(x, y);
    if (n <= 16)
      return small<16>(x, y);
    reduce(x, y);
  }
  template <int Kind, bool Sine, class In> void prepare(In x, T *w) const {
    if constexpr (Kind == 1)
      pack_first(x, w);
    else if constexpr (Kind == 2)
      pack_second<Sine>(x, w);
    else if constexpr (Kind == 3)
      pack_third<Sine>(x, w);
    else
      pack_fourth<Sine>(x, w);
  }
  template <int Kind, bool Sine, class Out> void finish(const T *w, Out y) const {
    if constexpr (Kind == 1)
      unpack_first(w, y);
    else if constexpr (Kind == 2)
      unpack_second<Sine>(w, y);
    else if constexpr (Kind == 3)
      unpack_third<Sine>(w, y);
    else
      unpack_fourth<Sine>(w, y);
  }
  template <int Kind, bool Sine, class In, class Out> void one(In x, Out y) {
    prepare<Kind, Sine>(x, input.data());
    fft->run(input.data(), output.data());
    finish<Kind, Sine>(output.data(), y);
  }
  template <class In, class Out> void reduce(In x, Out y) {
    switch (type) {
    case 1:
      return one<1, false>(x, y);
    case 2:
      return sine ? one<2, true>(x, y) : one<2, false>(x, y);
    case 3:
      return sine ? one<3, true>(x, y) : one<3, false>(x, y);
    default:
      return sine ? one<4, true>(x, y) : one<4, false>(x, y);
    }
  }
  size_t lanes() const noexcept { return width; }
  // Reduce a tile of independent rows to one batched transform. Gather all
  // input rows before overwriting their storage in an in-place transform.
  template <int Kind, bool Sine, bool Strided>
  size_t tile(const T *x, T *y, size_t sx, size_t sy, size_t count,
              size_t step = 1) {
    size_t k = 0;
    for (; k + width <= count; k += width) {
      for (size_t i = 0; i < width; i++) {
        auto a = x + (k + i) * sx;
        auto w = input.data() + i * pitch;
        if constexpr (Strided)
          prepare<Kind, Sine>(Row<const T>{a, step}, w);
        else
          prepare<Kind, Sine>(a, w);
      }
      group->run(input.data(), output.data(), pitch, pitch, width);
      for (size_t i = 0; i < width; i++) {
        auto b = y + (k + i) * sy;
        auto w = output.data() + i * pitch;
        if constexpr (Strided)
          finish<Kind, Sine>(w, Row<T>{b, step});
        else
          finish<Kind, Sine>(w, b);
      }
    }
    return k;
  }
  template <bool Strided = false>
  size_t grouped(const T *x, T *y, size_t sx, size_t sy, size_t count,
                 size_t step = 1) {
    if (!group || count < width)
      return 0;
    switch (type) {
    case 1:
      return tile<1, false, Strided>(x, y, sx, sy, count, step);
    case 2:
      return sine ? tile<2, true, Strided>(x, y, sx, sy, count, step)
                  : tile<2, false, Strided>(x, y, sx, sy, count, step);
    case 3:
      return sine ? tile<3, true, Strided>(x, y, sx, sy, count, step)
                  : tile<3, false, Strided>(x, y, sx, sy, count, step);
    default:
      return sine ? tile<4, true, Strided>(x, y, sx, sy, count, step)
                  : tile<4, false, Strided>(x, y, sx, sy, count, step);
    }
  }
  const char *name() const noexcept override {
    return matrix.empty() ? fft->name() : "direct-r2r";
  }
};
} // namespace wtfft
