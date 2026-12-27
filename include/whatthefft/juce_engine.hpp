#pragma once
// Include only from the end of JUCE's juce_FFT.cpp translation unit.
// FFT::Instance and EngineImpl are internal to that file.
#include "../whatthefft.h"
#include <algorithm>
#include <memory>
#include <new>

namespace juce::dsp {
namespace {
struct WhatTheFFTEngine final : FFT::Instance {
  // Prefer the platform engines if the application has enabled them.
  static constexpr int priority = 0;
  using Handle = std::unique_ptr<wtfft_plan, decltype(&wtfft_destroy)>;
  const int n;
  Handle forward, inverse, real_forward, real_inverse;
  mutable SpinLock lock;

  explicit WhatTheFFTEngine(int length) noexcept
      : n(length),
        forward(wtfft_create(n, WTFFT_C2C, WTFFT_F32, -1, 1), wtfft_destroy),
        inverse(wtfft_create(n, WTFFT_C2C, WTFFT_F32, 1, 1.0 / n), wtfft_destroy),
        real_forward(wtfft_create(n, WTFFT_R2C, WTFFT_F32, -1, 1), wtfft_destroy),
        real_inverse(wtfft_create(n, WTFFT_C2R, WTFFT_F32, 1, 1.0 / n),
                     wtfft_destroy) {}

  static FFT::Instance *create(int order) {
    if (order < 1 || order > 24)
      return nullptr;
    std::unique_ptr<WhatTheFFTEngine> p(new (std::nothrow)
                                            WhatTheFFTEngine(1 << order));
    if (!p || !p->forward || !p->inverse || !p->real_forward || !p->real_inverse)
      return nullptr;
    return p.release();
  }

  void perform(const Complex<float> *x, Complex<float> *y,
               bool back) const noexcept override {
    const SpinLock::ScopedLockType guard(lock);
    wtfft_execute(back ? inverse.get() : forward.get(), x, y);
  }
  void performRealOnlyForwardTransform(float *x,
                                       bool compact) const noexcept override {
    const SpinLock::ScopedLockType guard(lock);
    wtfft_execute(real_forward.get(), x, x);
    if (!compact) {
      for (int k = 1; k < n / 2; k++) {
        x[2 * (n - k)] = x[2 * k];
        x[2 * (n - k) + 1] = -x[2 * k + 1];
      }
    }
  }
  void performRealOnlyInverseTransform(float *x) const noexcept override {
    const SpinLock::ScopedLockType guard(lock);
    wtfft_execute(real_inverse.get(), x, x);
    std::fill_n(x + n, n, 0.0f);
  }
};
FFT::EngineImpl<WhatTheFFTEngine> whatTheFFTRegistration;
} // namespace
} // namespace juce::dsp
