#include "columns.hpp"
#include "whatthefft.h"
#include <cstdint>

namespace wtfft {
namespace {
// Cooley-Tukey with a matrix of A rows and B columns. Take a packet of
// L column FFTs together, fuse the rotation with a tiled transpose, then
// take L row FFTs together. The final transpose writes adjacent packets
// in frequency order. All input is consumed before the first output store.
template <class T, bool Real> class Blocked : public Kernel<T> {
protected:
  using Layout = columns::Tile<T>;
  using Z = typename Layout::Z;
  using V = typename Layout::V;
  using O = typename Layout::O;
  using P = Pair<T>;
  static constexpr int L = Layout::L;
  static constexpr int group = 32, chunk = 4;
  const int n, a, h, b, pitch;
  const bool exchange;
  const T scale;
  columns::Column<T> col, row;
  std::unique_ptr<Z[]> matrix, rows;
  std::vector<Z> fine, nyquist;
  std::vector<P> coarse, rot;
  std::vector<T> edge;
  KernelPtr<T> last;

  Z weight(int i, int j) const {
    if constexpr (Real) {
      T r[L], im[L];
      for (int k = 0; k < L; k++) {
        auto w = P::root(i * (j + k), n);
        r[k] = w.r;
        im[k] = w.i;
      }
      return {O::load(r), O::load(im)};
    } else {
      T w[2 * L];
      for (int k = 0; k < L; k++)
        P::root(i * (j + k), n).store(w + 2 * k);
      return Layout::load(w);
    }
  }
  // A real column packs odd and even samples into the two components
  // of an h-point complex column. Its Nyquist bin maps to a separate
  // row. The other h bins are recovered from pairs of conjugate bins.
  Z *unpack(Z *p, int j) {
    T d[L], v[L];
    O::store(d, p[0].i - p[0].r);
    for (int t = 0; t < L; t++)
      v[t] = d[Layout::map(t)];
    auto z = O::load(v);
    auto w = nyquist[j / L];
    Layout::store(edge.data() + 2 * j, {z * w.r, z * w.i});
    Z *out = p == col.first.get() ? col.second.get() : col.first.get();
    for (int i = 0; i < h; i++) {
      auto q = p[i == 0 ? 0 : h - i];
      q.i = -q.i;
      out[i] = (p[i] - q) + lane::rotate(p[i] + q, rot[i]);
    }
    return out;
  }
  template <bool Swap> void pass(const T *x) {
    for (int j = 0; j < b; j += L) {
      auto src = col.first.get();
      for (int i = 0; i < h; i++) {
        if constexpr (Real) {
          src[i] = {O::load(x + (2 * i + 1) * b + j), O::load(x + 2 * i * b + j)};
        } else {
          auto z = Layout::load(x + 2 * (i * b + j));
          src[i] = Swap ? Layout::exchange(z) : z;
        }
      }
      auto p = col.apply(src);
      if constexpr (Real)
        p = unpack(p, j);
      // Factor W_n^(ij) into a short repeating table and one scalar
      // twiddle per group of columns, avoiding an n-entry root table.
      const Z *lo = fine.data() + j % group / L * h;
      const P *hi = coarse.data() + j / group * h;
      for (int i = 0; i < h; i++)
        p[i] = Layout::mul(p[i], lane::rotate(lo[i], hi[i]));
      for (int i = 0; i < h; i += L)
        Layout::template transpose<Real, false>(p + i,
                                                matrix.get() + i / L * pitch + j);
    }
  }
  static V reverse(V z) {
    if constexpr (L == 4)
      return _mm256_permute4x64_pd(z, 0x1b);
    else
      return _mm256_permutevar8x32_ps(z, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
  }
  void store_real(T *y, int i, int count) {
    const V factor = O::splat(T(.5) * scale);
    for (int j = 0; j < b / 2; j++)
      for (int k = 0; k < count; k++) {
        auto z = rows[k * pitch + j];
        Layout::store(y + 2 * (j * a + (i + k) * L), {z.i * factor, z.r * factor});
      }
    // Fold the upper half of the rows into the compact output.
    for (int j = b / 2; j < b; j++)
      for (int k = 0; k < count; k++) {
        auto z = rows[k * pitch + j];
        Layout::store(y + 2 * (n - j * a - (i + k + 1) * L + 1),
                      {reverse(z.i) * factor, -reverse(z.r) * factor});
      }
  }
  template <bool Swap, bool Stream> void finish(T *y) {
    for (int i = 0; i < h / L; i += chunk) {
      int count = std::min(chunk, h / L - i);
      for (int k = 0; k < count; k++) {
        auto p = row.apply(matrix.get() + (i + k) * pitch);
        Z *dst = rows.get() + k * pitch;
        if (!Real && scale != T(1)) {
          for (int j = 0; j < b; j++)
            dst[j] = lane::times_scalar(p[j], scale);
        } else {
          std::copy_n(p, b, dst);
        }
      }
      if constexpr (Real) {
        store_real(y, i, count);
      } else {
        for (int j = 0; j < b; j++)
          for (int k = 0; k < count; k++) {
            auto z = rows[k * pitch + j];
            Layout::template store<Stream>(y + 2 * (j * a + (i + k) * L),
                                           Swap ? Layout::exchange(z) : z);
          }
      }
    }
    if constexpr (Real) {
      last->run(edge.data(), edge.data());
      for (int j = 0; j < b / 2; j++)
        P::load(edge.data() + 2 * j).store(y + 2 * (j * a + h));
      y[1] = y[n + 1] = T(0);
    }
    if constexpr (Stream)
      _mm_sfence();
  }
  template <bool Swap> void execute(const T *x, T *y) {
    pass<Swap>(x);
    if constexpr (!Real)
      if (reinterpret_cast<std::uintptr_t>(y) % 32 == 0)
        return finish<Swap, true>(y);
    finish<Swap, false>(y);
  }

public:
  Blocked(int n, int sign, T scale, int height)
      : n(n), a(height), h(Real ? a / 2 : a), b(n / a), pitch(b + 1),
        exchange(sign < 0), scale(scale), col(h), row(b),
        matrix(new Z[h / L * pitch]), rows(new Z[chunk * pitch]),
        fine(group / L * h), coarse((b + group - 1) / group * h) {
    for (int j = 0; j < group; j += L)
      for (int i = 0; i < h; i++)
        fine[j / L * h + i] = weight(i, j);
    for (int j = 0; j < b; j += group)
      for (int i = 0; i < h; i++)
        coarse[j / group * h + i] = P::root(i * j, n);
    if constexpr (Real) {
      last = complex_plan<T>(b, -1, scale);
      edge.resize(2 * b);
      nyquist.resize(b / L);
      rot.resize(h);
      for (int j = 0; j < b; j += L) {
        T w[2 * L];
        for (int k = 0; k < L; k++)
          P::root(-h * (j + k), n).store(w + 2 * k);
        nyquist[j / L] = Layout::load(w);
      }
      for (int i = 0; i < h; i++) {
        auto w = P::root(i, a);
        rot[i] = {-w.i, w.r};
      }
    }
  }
  void run(const T *x, T *y) override {
    if constexpr (!Real)
      if (exchange)
        return execute<true>(x, y);
    execute<false>(x, y);
  }
  const char *name() const noexcept override {
    return Real ? "avx2-blocked-real" : "avx2-blocked";
  }
};
// Store the filter in the blocked spectral order. The row FFT and
// its inverse are adjacent, so the product stays in first-level cache.
// For Bluestein the order of the intermediate spectrum is private.
// Save the transformed chirp in the row order used by Blocked. Transform
// each row, multiply by its filter and transform it back while it is hot.
// The final column pass undoes the transpose and writes just the requested
// bins. The conjugations allow the same positive-sign FFT in both passes.
template <class T>
class BlockedFilter final : public FusedConvolution<T>, private Blocked<T, false> {
  using B = Blocked<T, false>;
  using Z = typename B::Z;
  using Layout = typename B::Layout;
  using P = Pair<T>;
  using B::b;
  using B::coarse;
  using B::col;
  using B::fine;
  using B::h;
  using B::matrix;
  using B::n;
  using B::pitch;
  using B::row;
  static constexpr int L = B::L, group = B::group;
  std::unique_ptr<Z[]> filter;
  int in, out;

public:
  BlockedFilter(int n, int a, int inputs, int outputs)
      : B(n, 1, T(1), a), filter(new Z[n / L]), in(inputs), out(outputs) {}
  void prepare(const T *work, T factor) override {
    this->template pass<false>(work);
    for (int i = 0; i < h / L; i++) {
      auto z = row.apply(matrix.get() + i * pitch);
      for (int j = 0; j < b; j++)
        filter[i * b + j] = lane::times_scalar(z[j], factor / T(n));
    }
  }
  using O = typename Layout::O;
  using V = typename O::V;
  // Layout::load exchanges the two middle 64-bit chunks to split the
  // real and imaginary lanes. Scalar real inputs need the same permutation.
  static V reorder(V v) {
    if constexpr (L == 4)
      return _mm256_permute4x64_pd(v, 0xd8);
    else
      return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xd8));
  }
  template <bool ComplexInput, bool ComplexOutput>
  void start(const T *x, const T *chirp) {
    // A partial final vector is the only position needing padding.
    T tail[2 * L] = {}, weight[2 * L] = {};
    constexpr int stride = ComplexInput ? 2 : 1;
    int full = in - in % L;
    if (full < in) {
      std::copy_n(x + full * stride, (in - full) * stride, tail);
      std::copy_n(chirp + full * 2, (in - full) * 2, weight);
    }
    for (int j = 0; j < b; j += L) {
      auto data = col.first.get();
      auto load = [&](const T *p, const T *q) {
        Z w = Layout::load(q);
        if constexpr (ComplexInput)
          return Layout::mul(Layout::load(p), w);
        else {
          V v = reorder(O::load(p));
          return Z{v * w.r, v * w.i};
        }
      };
      int i = 0;
      for (; i * b + j < full; i++) {
        int at = i * b + j;
        data[i] = load(x + at * stride, chirp + 2 * at);
      }
      if (i * b + j < in)
        data[i++] = load(tail, weight);
      if constexpr (!ComplexOutput)
        if (j == 0) {
          data[0].r[0] = x[0] * T(.5);
          data[0].i[0] = 0;
        }
      bool half = i <= h / 2 && h % 4 == 0 && h > 4;
      std::fill(data + i, data + (half ? h / 2 : h), Z{});
      auto p = half ? col.half_input(data) : col.apply(data);
      auto lo = fine.data() + j % group / L * h;
      auto hi = coarse.data() + j / group * h;
      for (int i = 0; i < h; i++)
        p[i] = Layout::mul(p[i], lane::rotate(lo[i], hi[i]));
      for (int i = 0; i < h; i += L)
        Layout::transpose(p + i, matrix.get() + i / L * pitch + j);
    }
  }
  void middle() {
    for (int i = 0; i < h / L; i++) {
      auto x = matrix.get() + i * pitch;
      auto p = row.apply(x);
      auto data = row.first.get();
      auto q = filter.get() + i * b;
      for (int j = 0; j < b; j++) {
        Z z = Layout::mul(p[j], q[j]);
        data[j] = {z.r, -z.i};
      }
      auto v = row.apply(data);
      std::copy_n(v, b, x);
    }
  }
  template <bool ComplexOutput> void finish(const T *chirp, T *y) {
    constexpr int stride = ComplexOutput ? 2 : 1;
    int full = out - out % L;
    for (int j = 0; j < b; j += L) {
      auto data = col.first.get();
      for (int i = 0; i < h; i += L)
        Layout::transpose(matrix.get() + i / L * pitch + j, data + i);
      auto lo = fine.data() + j % group / L * h;
      auto hi = coarse.data() + j / group * h;
      for (int i = 0; i < h; i++)
        data[i] = Layout::mul(data[i], lane::rotate(lo[i], hi[i]));
      auto p = col.apply(data);
      auto save = [&](Z z, const T *w, T *dst) {
        auto c = Layout::load(w);
        if constexpr (ComplexOutput) {
          Layout::store(dst, Layout::mul({z.r, -z.i}, c));
        } else {
          auto v = O::madd(z.r, c.r, z.i * c.i);
          O::store(dst, reorder(v + v));
        }
      };
      int i = 0;
      for (; i * b + j < full; i++) {
        int at = i * b + j;
        save(p[i], chirp + 2 * at, y + at * stride);
      }
      if (i * b + j < out) {
        T last[2 * L] = {}, w[2 * L] = {};
        std::copy_n(chirp + 2 * full, 2 * (out - full), w);
        save(p[i], w, last);
        std::copy_n(last, stride * (out - full), y + stride * full);
      }
    }
  }
  void apply(const T *x, const T *chirp, T *y, bool real, bool inv) override {
    if (!real)
      start<true, true>(x, chirp);
    else if (inv)
      start<true, false>(x, chirp);
    else
      start<false, true>(x, chirp);
    middle();
    if (real && inv)
      finish<false>(chirp, y);
    else
      finish<true>(chirp, y);
    if (real && !inv)
      y[1] = T(0);
  }
};
} // namespace

template <class T>
std::unique_ptr<FusedConvolution<T>> convolution_plan(int n, int inputs,
                                                      int outputs) {
  constexpr int L = 32 / sizeof(T);
  // Keep one working column near the L1 capacity. Both dimensions
  // must be whole packets for the transposes.
  if (n > WTFFT_MAX_LENGTH || n % (L * L))
    return {};
  constexpr int target = 64 * L;
  int best = 0;
  for (int a = L; a <= 1024; a += L) {
    if (n % (a * L) || n / a > 65536)
      continue;
    if (best == 0 || (a <= target) || (a * best < target * target))
      best = a;
  }
  if (best)
    return std::make_unique<BlockedFilter<T>>(n, best, inputs, outputs);
  return {};
}
template std::unique_ptr<FusedConvolution<float>> convolution_plan(int, int, int);
template std::unique_ptr<FusedConvolution<double>> convolution_plan(int, int, int);

template <class T> KernelPtr<T> matrix_plan(int n, int sign, T scale, bool real) {
  // Use the extra transpose only once a transform spills out of cache.
  // The double power-of-two kernel already processes medium rows in stripes.
  constexpr int l = 32 / sizeof(T);
  int step = real ? 2 * l : l;
  if (n > WTFFT_MAX_LENGTH || n % (step * l) ||
      n * sizeof(T) * (real ? 1 : 2) < (6u << 20))
    return {};
  int m = n;
  for (int r : {2, 3, 5})
    while (m % r == 0)
      m /= r;
  if (m != 1)
    return {};
  if (sizeof(T) == 8 && !(n & (n - 1)) && n <= (1 << 20))
    return {};
  for (int a = 1024; a >= 128; a -= step) {
    if (n % (a * l) || n / a > 65536)
      continue;
    if (real)
      return std::make_unique<Blocked<T, true>>(n, sign, scale, a);
    return std::make_unique<Blocked<T, false>>(n, sign, scale, a);
  }
  return {};
}
template KernelPtr<double> matrix_plan(int, int, double, bool);
template KernelPtr<float> matrix_plan(int, int, float, bool);
} // namespace wtfft
