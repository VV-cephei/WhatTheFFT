#pragma once
// C++17 source adapter for a subset of the FFTW3 API. Add this directory
// to the include path of a specific consumer. Do not combine the two
// headers in one translation unit or pass plans between libraries.
#ifdef FFTW3_H
#error                                                                              \
    "Choose either FFTW3 or the WhatTheFFT source adapter for this translation unit."
#endif
#include "../../whatthefft.h"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>

#define FFTW_FORWARD (-1)
#define FFTW_BACKWARD (+1)
#define FFTW_MEASURE 0U
#define FFTW_DESTROY_INPUT 1U
#define FFTW_UNALIGNED 2U
#define FFTW_CONSERVE_MEMORY 4U
#define FFTW_EXHAUSTIVE 8U
#define FFTW_PRESERVE_INPUT 16U
#define FFTW_PATIENT 32U
#define FFTW_ESTIMATE 64U
#define FFTW_WISDOM_ONLY (1U << 21)

namespace whatthefft::compat {
template <class T> using Complex = T[2];

inline void *allocate(size_t bytes) {
  return ::operator new(bytes, std::align_val_t(64), std::nothrow);
}
inline void release(void *p) {
  ::operator delete(p, std::align_val_t(64));
}
template <class T> T *allocate_array(size_t n) {
  if (n > SIZE_MAX / sizeof(T))
    return nullptr;
  return static_cast<T *>(allocate(n * sizeof(T)));
}

template <class T> struct BoundPlan {
  std::unique_ptr<wtfft_plan, decltype(&wtfft_destroy)> kernel{nullptr,
                                                               wtfft_destroy};
  void *input = nullptr, *output = nullptr;
  size_t count = 0, dx = 0, dy = 0;
  wtfft_kind kind = WTFFT_C2C;
  std::mutex mutex;
  void run(void *in, void *out) {
    if (count == 0)
      return;
    if (!in || !out) {
      errno = EINVAL;
      return;
    }
    std::lock_guard<std::mutex> guard(mutex);
    size_t a = wtfft_input_bytes(kernel.get()), b = wtfft_output_bytes(kernel.get());
    if (in == out) {
      if (count > 1 && (dx != dy || dx < std::max(a, b))) {
        errno = EINVAL;
        return;
      }
      a = b = std::max(a, b);
    }
    if (count == 1 || (dx == a && dy == b)) {
      if (int e = wtfft_many(kernel.get(), in, out, count))
        errno = e;
      return;
    }
    auto x = static_cast<unsigned char *>(in);
    auto y = static_cast<unsigned char *>(out);
    for (size_t i = 0; i < count; i++) {
      if (int e = wtfft_execute(kernel.get(), x + i * dx, y + i * dy)) {
        errno = e;
        return;
      }
    }
  }
};

template <class T> struct API {
  using P = BoundPlan<T> *;
  using C = Complex<T>;
  static P make(int rank, const int *n, int count, void *in, const int *ie, int is,
                int id, void *out, const int *oe, int os, int od, int sign,
                wtfft_kind kind, unsigned flags) {
    auto bad = []() -> P {
      errno = EINVAL;
      return nullptr;
    };
    if (!n || rank < 1 || rank > WTFFT_MAX_RANK || count < 0 || is != 1 || os != 1 ||
        id < 0 || od < 0 || (flags & ~127u))
      return bad();
    for (int j = 0; j < rank; j++) {
      if (n[j] < 1 || n[j] > WTFFT_MAX_LENGTH)
        return bad();
      int compact = j == rank - 1 ? n[j] / 2 + 1 : n[j];
      if ((ie && ie[j] != (kind == WTFFT_C2R ? compact : n[j])) ||
          (oe && oe[j] != (kind == WTFFT_R2C ? compact : n[j])))
        return bad();
    }
    std::unique_ptr<BoundPlan<T>> p(new (std::nothrow) BoundPlan<T>());
    if (!p) {
      errno = ENOMEM;
      return nullptr;
    }
    auto precision = sizeof(T) == 4 ? WTFFT_F32 : WTFFT_F64;
    p->kernel.reset(wtfft_create_nd(rank, n, kind, precision, sign, 1));
    if (!p->kernel)
      return nullptr;
    p->count = count;
    p->kind = kind;
    p->input = in;
    p->output = out;
    size_t a = wtfft_input_bytes(p->kernel.get()),
           b = wtfft_output_bytes(p->kernel.get());
    size_t isize = kind == WTFFT_R2C ? sizeof(T) : sizeof(C);
    size_t osize = kind == WTFFT_C2R ? sizeof(T) : sizeof(C);
    if (size_t(id) > SIZE_MAX / isize || size_t(od) > SIZE_MAX / osize)
      return bad();
    p->dx = size_t(id) * isize;
    p->dy = size_t(od) * osize;
    if (count > 1 && (p->dx < a || p->dy < b ||
                      std::max(p->dx, p->dy) > size_t(PTRDIFF_MAX) / p->count ||
                      (in && in == out && p->dx != p->dy)))
      return bad();
    return p.release();
  }
  static P many(int rank, const int *n, int count, C *x, const int *ie, int is,
                int id, C *y, const int *oe, int os, int od, int sign,
                unsigned flags) {
    return make(rank, n, count, x, ie, is, id, y, oe, os, od, sign, WTFFT_C2C,
                flags);
  }
  static P many_real(int rank, const int *n, int count, T *x, const int *ie, int is,
                     int id, C *y, const int *oe, int os, int od, unsigned flags) {
    return make(rank, n, count, x, ie, is, id, y, oe, os, od, -1, WTFFT_R2C, flags);
  }
  static P many_inverse(int rank, const int *n, int count, C *x, const int *ie,
                        int is, int id, T *y, const int *oe, int os, int od,
                        unsigned flags) {
    return make(rank, n, count, x, ie, is, id, y, oe, os, od, 1, WTFFT_C2R, flags);
  }
  static P dft(int rank, const int *n, C *x, C *y, int sign, unsigned flags) {
    return many(rank, n, 1, x, nullptr, 1, 0, y, nullptr, 1, 0, sign, flags);
  }
  static P real(int rank, const int *n, T *x, C *y, unsigned flags) {
    return many_real(rank, n, 1, x, nullptr, 1, 0, y, nullptr, 1, 0, flags);
  }
  static P inverse(int rank, const int *n, C *x, T *y, unsigned flags) {
    return many_inverse(rank, n, 1, x, nullptr, 1, 0, y, nullptr, 1, 0, flags);
  }
  static void execute(P p) { p->run(p->input, p->output); }
  static void complex_exec(P p, C *x, C *y) {
    if (p->kind != WTFFT_C2C) {
      errno = EINVAL;
      return;
    }
    p->run(x, y);
  }
  static void forward_exec(P p, T *x, C *y) {
    if (p->kind != WTFFT_R2C) {
      errno = EINVAL;
      return;
    }
    p->run(x, y);
  }
  static void inverse_exec(P p, C *x, T *y) {
    if (p->kind != WTFFT_C2R) {
      errno = EINVAL;
      return;
    }
    p->run(x, y);
  }
  static void destroy(P p) { delete p; }
};
} // namespace whatthefft::compat

// Aliases point into our own namespace. No FFTW symbol is exported.
using fftw_plan = whatthefft::compat::API<double>::P;
using fftw_complex = whatthefft::compat::API<double>::C;
static constexpr auto fftw_malloc = &whatthefft::compat::allocate;
static constexpr auto fftw_free = &whatthefft::compat::release;
static constexpr auto fftw_alloc_real = &whatthefft::compat::allocate_array<double>;
static constexpr auto fftw_alloc_complex =
    &whatthefft::compat::allocate_array<fftw_complex>;
static constexpr auto fftw_plan_dft = &whatthefft::compat::API<double>::dft;
static constexpr auto fftw_plan_dft_r2c = &whatthefft::compat::API<double>::real;
static constexpr auto fftw_plan_dft_c2r = &whatthefft::compat::API<double>::inverse;
static constexpr auto fftw_plan_many_dft = &whatthefft::compat::API<double>::many;
static constexpr auto fftw_plan_many_dft_r2c =
    &whatthefft::compat::API<double>::many_real;
static constexpr auto fftw_plan_many_dft_c2r =
    &whatthefft::compat::API<double>::many_inverse;
static constexpr auto fftw_execute = &whatthefft::compat::API<double>::execute;
static constexpr auto fftw_execute_dft =
    &whatthefft::compat::API<double>::complex_exec;
static constexpr auto fftw_execute_dft_r2c =
    &whatthefft::compat::API<double>::forward_exec;
static constexpr auto fftw_execute_dft_c2r =
    &whatthefft::compat::API<double>::inverse_exec;
static constexpr auto fftw_destroy_plan = &whatthefft::compat::API<double>::destroy;
static inline fftw_plan fftw_plan_dft_1d(int n0, fftw_complex *x, fftw_complex *y,
                                         int sign, unsigned flags) {
  int n[] = {n0};
  return fftw_plan_dft(1, n, x, y, sign, flags);
}
static inline fftw_plan fftw_plan_dft_2d(int n0, int n1, fftw_complex *x,
                                         fftw_complex *y, int sign, unsigned flags) {
  int n[] = {n0, n1};
  return fftw_plan_dft(2, n, x, y, sign, flags);
}
static inline fftw_plan fftw_plan_dft_3d(int n0, int n1, int n2, fftw_complex *x,
                                         fftw_complex *y, int sign, unsigned flags) {
  int n[] = {n0, n1, n2};
  return fftw_plan_dft(3, n, x, y, sign, flags);
}
static inline fftw_plan fftw_plan_dft_r2c_1d(int n0, double *x, fftw_complex *y,
                                             unsigned flags) {
  int n[] = {n0};
  return fftw_plan_dft_r2c(1, n, x, y, flags);
}
static inline fftw_plan fftw_plan_dft_r2c_2d(int n0, int n1, double *x,
                                             fftw_complex *y, unsigned flags) {
  int n[] = {n0, n1};
  return fftw_plan_dft_r2c(2, n, x, y, flags);
}
static inline fftw_plan fftw_plan_dft_r2c_3d(int n0, int n1, int n2, double *x,
                                             fftw_complex *y, unsigned flags) {
  int n[] = {n0, n1, n2};
  return fftw_plan_dft_r2c(3, n, x, y, flags);
}
static inline fftw_plan fftw_plan_dft_c2r_1d(int n0, fftw_complex *x, double *y,
                                             unsigned flags) {
  int n[] = {n0};
  return fftw_plan_dft_c2r(1, n, x, y, flags);
}
static inline fftw_plan fftw_plan_dft_c2r_2d(int n0, int n1, fftw_complex *x,
                                             double *y, unsigned flags) {
  int n[] = {n0, n1};
  return fftw_plan_dft_c2r(2, n, x, y, flags);
}
static inline fftw_plan fftw_plan_dft_c2r_3d(int n0, int n1, int n2, fftw_complex *x,
                                             double *y, unsigned flags) {
  int n[] = {n0, n1, n2};
  return fftw_plan_dft_c2r(3, n, x, y, flags);
}
using fftwf_plan = whatthefft::compat::API<float>::P;
using fftwf_complex = whatthefft::compat::API<float>::C;
static constexpr auto fftwf_malloc = &whatthefft::compat::allocate;
static constexpr auto fftwf_free = &whatthefft::compat::release;
static constexpr auto fftwf_alloc_real = &whatthefft::compat::allocate_array<float>;
static constexpr auto fftwf_alloc_complex =
    &whatthefft::compat::allocate_array<fftwf_complex>;
static constexpr auto fftwf_plan_dft = &whatthefft::compat::API<float>::dft;
static constexpr auto fftwf_plan_dft_r2c = &whatthefft::compat::API<float>::real;
static constexpr auto fftwf_plan_dft_c2r = &whatthefft::compat::API<float>::inverse;
static constexpr auto fftwf_plan_many_dft = &whatthefft::compat::API<float>::many;
static constexpr auto fftwf_plan_many_dft_r2c =
    &whatthefft::compat::API<float>::many_real;
static constexpr auto fftwf_plan_many_dft_c2r =
    &whatthefft::compat::API<float>::many_inverse;
static constexpr auto fftwf_execute = &whatthefft::compat::API<float>::execute;
static constexpr auto fftwf_execute_dft =
    &whatthefft::compat::API<float>::complex_exec;
static constexpr auto fftwf_execute_dft_r2c =
    &whatthefft::compat::API<float>::forward_exec;
static constexpr auto fftwf_execute_dft_c2r =
    &whatthefft::compat::API<float>::inverse_exec;
static constexpr auto fftwf_destroy_plan = &whatthefft::compat::API<float>::destroy;
static inline fftwf_plan fftwf_plan_dft_1d(int n0, fftwf_complex *x,
                                           fftwf_complex *y, int sign,
                                           unsigned flags) {
  int n[] = {n0};
  return fftwf_plan_dft(1, n, x, y, sign, flags);
}
static inline fftwf_plan fftwf_plan_dft_2d(int n0, int n1, fftwf_complex *x,
                                           fftwf_complex *y, int sign,
                                           unsigned flags) {
  int n[] = {n0, n1};
  return fftwf_plan_dft(2, n, x, y, sign, flags);
}
static inline fftwf_plan fftwf_plan_dft_3d(int n0, int n1, int n2, fftwf_complex *x,
                                           fftwf_complex *y, int sign,
                                           unsigned flags) {
  int n[] = {n0, n1, n2};
  return fftwf_plan_dft(3, n, x, y, sign, flags);
}
static inline fftwf_plan fftwf_plan_dft_r2c_1d(int n0, float *x, fftwf_complex *y,
                                               unsigned flags) {
  int n[] = {n0};
  return fftwf_plan_dft_r2c(1, n, x, y, flags);
}
static inline fftwf_plan fftwf_plan_dft_r2c_2d(int n0, int n1, float *x,
                                               fftwf_complex *y, unsigned flags) {
  int n[] = {n0, n1};
  return fftwf_plan_dft_r2c(2, n, x, y, flags);
}
static inline fftwf_plan fftwf_plan_dft_r2c_3d(int n0, int n1, int n2, float *x,
                                               fftwf_complex *y, unsigned flags) {
  int n[] = {n0, n1, n2};
  return fftwf_plan_dft_r2c(3, n, x, y, flags);
}
static inline fftwf_plan fftwf_plan_dft_c2r_1d(int n0, fftwf_complex *x, float *y,
                                               unsigned flags) {
  int n[] = {n0};
  return fftwf_plan_dft_c2r(1, n, x, y, flags);
}
static inline fftwf_plan fftwf_plan_dft_c2r_2d(int n0, int n1, fftwf_complex *x,
                                               float *y, unsigned flags) {
  int n[] = {n0, n1};
  return fftwf_plan_dft_c2r(2, n, x, y, flags);
}
static inline fftwf_plan fftwf_plan_dft_c2r_3d(int n0, int n1, int n2,
                                               fftwf_complex *x, float *y,
                                               unsigned flags) {
  int n[] = {n0, n1, n2};
  return fftwf_plan_dft_c2r(3, n, x, y, flags);
}
