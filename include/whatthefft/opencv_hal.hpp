// OpenCV includes its custom HAL header from several different modules.
// Only install the DFT hooks where the core HAL has declared them.
#if defined(cv_hal_dftInit2D) && !defined(WHATTHEFFT_OPENCV_HAL_HPP)
#define WHATTHEFFT_OPENCV_HAL_HPP
#include "../whatthefft.h"
#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace wtfft_cv {
struct Transform {
  std::array<int, 6> key;
  std::unique_ptr<wtfft_plan, decltype(&wtfft_destroy)> plan{nullptr, wtfft_destroy};
  std::vector<float> single;
  std::vector<double> dbl;
  int count;
  bool rows, inverse;
  wtfft_kind kind;

  explicit Transform(const std::array<int, 6> &k) : key(k) {
    const int w = k[0], h = k[1], flags = k[5];
    rows = (flags & CV_HAL_DFT_ROWS) != 0;
    inverse = (flags & CV_HAL_DFT_INVERSE) != 0;
    count = rows ? h : 1;
    const int shape[] = {rows ? 1 : h, w};
    double scale = flags & CV_HAL_DFT_SCALE ? 1.0 / (double(shape[0]) * w) : 1.0;
    kind = k[3] == 2 && k[4] == 2 ? WTFFT_C2C : inverse ? WTFFT_C2R : WTFFT_R2C;
    plan.reset(wtfft_create_nd(2, shape, kind,
                               k[2] == CV_32F ? WTFFT_F32 : WTFFT_F64,
                               inverse ? 1 : -1, scale));
    if (plan && kind != WTFFT_C2C) {
      size_t size = size_t(h) * 2 * (w / 2 + 1);
      if (k[2] == CV_32F)
        single.resize(size);
      else
        dbl.resize(size);
    }
  }

  // Convert OpenCV's packed conjugate-symmetric (CCS) format. Interior
  // horizontal frequencies occupy pairs. DC and, for even widths, the
  // Nyquist column use the same packing vertically for a full 2D DFT.
  template <class T, bool pack, class S> void ccs(T *a, S *b) const {
    size_t w = key[0], h = key[1], stride = 2 * (w / 2 + 1);
    auto move = [&](size_t i, size_t j) {
      if constexpr (pack)
        a[i] = b[j];
      else
        b[j] = a[i];
    };
    for (size_t r = 0; r < h; r++) {
      if constexpr (pack)
        std::copy_n(b + r * stride + 2, (w - 1) / 2 * 2, a + r * w + 1);
      else
        std::copy_n(a + r * w + 1, (w - 1) / 2 * 2, b + r * stride + 2);
    }
    for (int edge = 0; edge <= (w % 2 == 0); edge++) {
      size_t x = edge * (w - 1), y = edge * w;
      for (size_t i = 0; i < (rows ? h : 1); i++) {
        move(i * w + x, i * stride + y);
        if constexpr (!pack)
          b[i * stride + y + 1] = 0;
      }
      if (rows)
        continue;
      for (size_t r = 1; r <= (h - 1) / 2; r++) {
        move((2 * r - 1) * w + x, r * stride + y);
        move(2 * r * w + x, r * stride + y + 1);
        if constexpr (!pack) {
          b[(h - r) * stride + y] = b[r * stride + y];
          b[(h - r) * stride + y + 1] = -b[r * stride + y + 1];
        }
      }
      if (h % 2 == 0) {
        move((h - 1) * w + x, h / 2 * stride + y);
        if constexpr (!pack)
          b[h / 2 * stride + y + 1] = 0;
      }
    }
  }

  template <class T> int run(const T *src, T *dst, T *tmp) {
    const size_t w = key[0], h = key[1], stride = 2 * (w / 2 + 1);
    if (kind == WTFFT_C2C)
      return wtfft_many(plan.get(), src, dst, count);
    if (inverse) {
      if (key[3] == 1)
        ccs<const T, false>(src, tmp);
      else
        for (size_t i = 0; i < h; i++)
          std::copy_n(src + i * 2 * w, stride, tmp + i * stride);
      return wtfft_many(plan.get(), tmp, dst, count);
    }
    if (wtfft_many(plan.get(), src, tmp, count))
      return -1;
    if (key[4] == 1)
      ccs<T, true>(dst, tmp);
    else
      for (size_t i = 0; i < h; i++) {
        auto p = dst + i * 2 * w;
        auto q = tmp + (rows || !i ? i : h - i) * stride;
        std::copy_n(tmp + i * stride, stride, p);
        for (size_t j = w / 2 + 1; j < w; j++) {
          p[2 * j] = q[2 * (w - j)];
          p[2 * j + 1] = -q[2 * (w - j) + 1];
        }
      }
    return 0;
  }
};

struct Context : cvhalDFT {
  std::shared_ptr<Transform> op;
  explicit Context(std::shared_ptr<Transform> t) : op(std::move(t)) {}
};

inline int init(cvhalDFT **ctx, int w, int h, int depth, int src, int dst, int flags,
                int nonzero) {
  bool inverse = (flags & CV_HAL_DFT_INVERSE) != 0;
  if (w <= 1 || h <= 0 || nonzero || !(flags & CV_HAL_DFT_IS_CONTINUOUS) ||
      (depth != CV_32F && depth != CV_64F) || src < 1 || src > 2 || dst < 1 ||
      dst > 2 || (src != dst && (inverse ? dst != 1 : src != 1)))
    return CV_HAL_ERROR_NOT_IMPLEMENTED;
  // Keep forward and inverse plans warm. An outstanding HAL context leases
  // its own scratch even if another caller requests exactly the same shape.
  try {
    static thread_local std::shared_ptr<Transform> cache[2];
    const std::array<int, 6> key{w, h, depth, src, dst, flags};
    auto &slot = cache[inverse];
    if (!slot || slot.use_count() != 1 || slot->key != key) {
      auto candidate = std::make_shared<Transform>(key);
      if (!candidate->plan)
        return CV_HAL_ERROR_NOT_IMPLEMENTED;
      slot = std::move(candidate);
    }
    *ctx = new Context(slot);
    return CV_HAL_ERROR_OK;
  } catch (...) {
    return CV_HAL_ERROR_NOT_IMPLEMENTED;
  }
}
inline int apply(cvhalDFT *ctx, const unsigned char *src, size_t, unsigned char *dst,
                 size_t) {
  auto &t = *static_cast<Context *>(ctx)->op;
  int status = t.key[2] == CV_32F
                   ? t.run(reinterpret_cast<const float *>(src),
                           reinterpret_cast<float *>(dst), t.single.data())
                   : t.run(reinterpret_cast<const double *>(src),
                           reinterpret_cast<double *>(dst), t.dbl.data());
  return status ? CV_HAL_ERROR_UNKNOWN : CV_HAL_ERROR_OK;
}
inline int release(cvhalDFT *ctx) {
  delete static_cast<Context *>(ctx);
  return CV_HAL_ERROR_OK;
}
} // namespace wtfft_cv
#undef cv_hal_dftInit2D
#undef cv_hal_dft2D
#undef cv_hal_dftFree2D
#define cv_hal_dftInit2D wtfft_cv::init
#define cv_hal_dft2D wtfft_cv::apply
#define cv_hal_dftFree2D wtfft_cv::release
// OpenCV 5.x at 16f4c7a calls the 1D release hook from ReplacementDFT2D.
// Only alias it when there is no competing 1D implementation.
static_assert(cv_hal_dftInit1D == hal_ni_dftInit1D,
              "WhatTheFFT requires exclusive use of the OpenCV DFT HAL");
#undef cv_hal_dftFree1D
#define cv_hal_dftFree1D wtfft_cv::release
#endif
