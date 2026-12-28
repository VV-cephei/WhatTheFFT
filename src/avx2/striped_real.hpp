#pragma once
#include "striped.hpp"

namespace wtfft::simd {
// A real transform uses an n/2-point complex FFT of consecutive pairs.
// Combine mirrored bins while the final rows are still in cache. This
// saves a pass over the entire output and a full-size rotation table.
template <int... R> class RealStrip final : public Kernel<double> {
  using Col = Striped<R...>;
  static constexpr int A = Col::A;
  Col col;
  static constexpr int rows = Col::real_rows;
  int n, b, pitch;
  double scale;
  std::vector<double> tw, rot;
  std::vector<Pair<double>> base;

public:
  RealStrip(int n, double scale)
      : col(n / 2, true), n(n), b(col.b), pitch(col.pitch), scale(scale), tw(2 * b),
        rot(b + 2), base(A / 2 + 1) {
    col.row.swap_output = true;

    for (int i = 1; i <= A / 2; i++) {
      auto z = Pair<double>::root(-i, n);
      base[i] = {z.i, -z.r};
    }
    for (int j = 0; j < b; j++) {
      auto z = Pair<double>::root(-j, 2 * b);
      z.store(tw.data() + 2 * j);
      if (j <= b / 2)
        Pair<double>{z.i, -z.r}.store(rot.data() + 2 * j);
    }
  }
  static inline V mirror(V x) {
    V r = _mm256_permute2f128_pd(x, x, 1);
    return _mm256_xor_pd(r, _mm256_setr_pd(0., -0., 0., -0.));
  }
  static inline V rotate(V x, V w) {
    return _mm256_fmaddsub_pd(x, _mm256_movedup_pd(w),
                              _mm256_permute_pd(x, 5) * _mm256_permute_pd(w, 15));
  }
  // The negative-frequency partner of bin k = j*A + i is
  // n/2 - k = (b-1-j)*A + (A-i). Factor the twiddle into one
  // rotation per row and one short table indexed by j.
  void combine(double *p, double *q, int i) {
    auto w = base[i];
    auto factor = _mm256_set1_pd(.5 * scale);
    V wr = _mm256_set1_pd(w.r), wi = _mm256_set1_pd(w.i);
    for (int j = 0; j < b; j += 2) {
      double *a = p + 2 * j, *c = q + 2 * (b - j - 2);
      auto x = _mm256_loadu_pd(a), y = mirror(_mm256_loadu_pd(c));
      auto u = x + y, v = x - y;
      auto r = _mm256_loadu_pd(tw.data() + 2 * j);
      auto angle = _mm256_fmaddsub_pd(wr, r, wi * _mm256_permute_pd(r, 5));
      auto d = rotate(v, angle);
      _mm256_storeu_pd(a, (u + d) * factor);
      _mm256_storeu_pd(c, mirror((u - d) * factor));
    }
  }
  template <bool Stream> void finish(double *m, double *p, double *y) {
    int span = 2 * pitch;
    double *q = p + span * (rows + 1);
    // The i=0 row is its own partner. Recover DC and Nyquist
    // separately and combine its remaining bins in natural order.
    col.row.execute(m, q);
    y[n] = (q[0] - q[1]) * scale;
    y[n + 1] = p[1] = 0;
    p[0] = (q[0] + q[1]) * scale;
    avx2_pairs(q, p, rot.data(), b, scale * .5);
    for (int i = 0; i < A / 2; i += rows) {
      for (int k = 1; k <= rows; k++) {
        double *l = p + span * k, *r = q + span * (rows - k);
        col.row.execute(m + span * (i + k), l);
        col.row.execute(m + span * (A - i - k), r);
        combine(l, r, i + k);
      }
      for (int j = 0; j < b; j += 4) {
        for (int k = 0; k < rows; k += 4) {
          Matrix::tile<Stream>(p + span * k + 2 * j, span, y + 2 * (j * A + i + k),
                               2 * A);
          Matrix::tile<Stream>(q + span * k + 2 * j, span,
                               y + 2 * (j * A + A - i - rows + k), 2 * A);
        }
      }
      // Carry one row to the next strip. This leaves the two
      // stores aligned and lets each strip write complete cache lines.
      std::copy_n(p + span * rows, 2 * b, p);
    }
    if constexpr (Stream)
      _mm_sfence();
  }
  void run(const double *x, double *y) override {
    auto m = Col::aligned(col.mid), p = Col::aligned(col.buf);
    col.template columns<true>(x, m);
    if (reinterpret_cast<std::uintptr_t>(y) % 32 == 0)
      finish<true>(m, p, y);
    else
      finish<false>(m, p, y);
  }
  const char *name() const noexcept override { return "avx2-striped-real"; }
};
} // namespace wtfft::simd
