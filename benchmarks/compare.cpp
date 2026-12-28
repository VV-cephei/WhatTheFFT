// Single-threaded forward and inverse transforms with reusable plans. Only this
// benchmark executable links external FFT implementations.
#include "whatthefft.hpp"
#include <fftw3.h>
#include <mkl_dfti.h>
#include <mkl_service.h>
#include <mkl_version.h>
#define POCKETFFT_CACHE_SIZE 1
#define POCKETFFT_NO_MULTITHREADING
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <pocketfft_hdronly.h>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
template <class F> double measure(F fn, int reps) {
  auto start = Clock::now();
  for (int j = 0; j < reps; ++j) {
    fn();
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  return std::chrono::duration<double, std::nano>(Clock::now() - start).count() /
         reps;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

template <class T> auto buffer(size_t n) {
  static_assert(std::is_trivially_destructible_v<T>);
  size_t bytes = (n * sizeof(T) + 63) / 64 * 64;
  std::unique_ptr<T, decltype(&std::free)> p(
      static_cast<T *>(std::aligned_alloc(64, bytes)), std::free);
  if (!p)
    throw std::bad_alloc();
  std::uninitialized_value_construct_n(p.get(), n);
  return p;
}

void check(MKL_LONG code) {
  if (code != DFTI_NO_ERROR)
    throw std::runtime_error(DftiErrorMessage(code));
}
struct Intel {
  DFTI_DESCRIPTOR_HANDLE p = nullptr;
  Intel(MKL_LONG n, MKL_LONG batch, bool single, bool real,
        [[maybe_unused]] bool inverse) {
    check(DftiCreateDescriptor(&p, single ? DFTI_SINGLE : DFTI_DOUBLE,
                               real ? DFTI_REAL : DFTI_COMPLEX, 1, n));
    check(DftiSetValue(p, DFTI_PLACEMENT, DFTI_NOT_INPLACE));
    if (real)
      check(DftiSetValue(p, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX));
    if (batch > 1) {
      check(DftiSetValue(p, DFTI_NUMBER_OF_TRANSFORMS, batch));
#if INTEL_MKL_VERSION >= 20260000
      check(DftiSetValue(p, DFTI_FWD_DISTANCE, n));
      check(DftiSetValue(p, DFTI_BWD_DISTANCE, real ? n / 2 + 1 : n));
#else
      check(DftiSetValue(p, DFTI_INPUT_DISTANCE, real && inverse ? n / 2 + 1 : n));
      check(DftiSetValue(p, DFTI_OUTPUT_DISTANCE, real && !inverse ? n / 2 + 1 : n));
#endif
    }
    check(DftiCommitDescriptor(p));
  }
  ~Intel() { DftiFreeDescriptor(&p); }
};

template <class T, bool Real, bool Inverse = false>
void run(int n, int batch, int cycles, int seed) {
  using C = std::complex<T>;
  using Input = std::conditional_t<Real && !Inverse, T, C>;
  using Output = std::conditional_t<Real && Inverse, T, C>;
  constexpr bool single = std::is_same_v<T, float>;
  const int bins = Real ? n / 2 + 1 : n;
  const int nx = Inverse ? bins : n, ny = Inverse ? n : bins;
  int in_count = batch * nx, out_count = batch * ny;
  auto x = buffer<Input>(in_count), y = buffer<Output>(out_count);
  auto src = x.get();
  auto dst = y.get();
  std::vector<Input> copy(in_count);
  std::vector<Output> ref(out_count);

  constexpr int sign = Inverse ? FFTW_BACKWARD : FFTW_FORWARD;
  constexpr auto layout = Real ? (Inverse ? WTFFT_C2R : WTFFT_R2C) : WTFFT_C2C;
  whatthefft::Plan<T> plan(n, Inverse ? WTFFT_BACKWARD : WTFFT_FORWARD, 1, layout);
  Intel intel(n, batch, single, Real, Inverse);
  pocketfft::shape_t shape, axes;
  pocketfft::stride_t is, os;
  if (batch > 1) {
    shape.push_back(batch);
    is.push_back(ptrdiff_t(nx * sizeof(Input)));
    os.push_back(ptrdiff_t(ny * sizeof(Output)));
  }
  axes.push_back(shape.size());
  shape.push_back(n);
  is.push_back(sizeof(Input));
  os.push_back(sizeof(Output));
  // FFTW may overwrite the compact input by default for C2R. All
  // backends must support the same read-only input across repetitions.
  constexpr unsigned how =
      FFTW_MEASURE | (Real && Inverse ? FFTW_PRESERVE_INPUT : 0);
  std::conditional_t<single, fftwf_plan, fftw_plan> fp;
  if constexpr (single) {
    auto out = reinterpret_cast<fftwf_complex *>(dst);
    if constexpr (Real && Inverse)
      fp = fftwf_plan_many_dft_c2r(1, &n, batch,
                                   reinterpret_cast<fftwf_complex *>(src), nullptr,
                                   1, bins, dst, nullptr, 1, n, how);
    else if constexpr (Real)
      fp = fftwf_plan_many_dft_r2c(1, &n, batch, src, nullptr, 1, n, out, nullptr, 1,
                                   bins, how);
    else
      fp = fftwf_plan_many_dft(1, &n, batch, reinterpret_cast<fftwf_complex *>(src),
                               nullptr, 1, n, out, nullptr, 1, n, sign, how);
  } else {
    auto out = reinterpret_cast<fftw_complex *>(dst);
    if constexpr (Real && Inverse)
      fp =
          fftw_plan_many_dft_c2r(1, &n, batch, reinterpret_cast<fftw_complex *>(src),
                                 nullptr, 1, bins, dst, nullptr, 1, n, how);
    else if constexpr (Real)
      fp = fftw_plan_many_dft_r2c(1, &n, batch, src, nullptr, 1, n, out, nullptr, 1,
                                  bins, how);
    else
      fp = fftw_plan_many_dft(1, &n, batch, reinterpret_cast<fftw_complex *>(src),
                              nullptr, 1, n, out, nullptr, 1, n, sign, how);
  }
  if (!fp)
    throw std::runtime_error("FFTW planning failed");
  auto ours = [&] { plan.many(src, dst, batch); };
  auto fftw = [&] {
    if constexpr (single)
      fftwf_execute(fp);
    else
      fftw_execute(fp);
  };
  auto mkl = [&] {
    if constexpr (Inverse)
      check(DftiComputeBackward(intel.p, src, dst));
    else
      check(DftiComputeForward(intel.p, src, dst));
  };
  auto pocket = [&] {
    if constexpr (Real && Inverse)
      pocketfft::c2r(shape, is, os, axes.back(), false, src, dst, T(1), 1);
    else if constexpr (Real)
      pocketfft::r2c(shape, is, os, axes.back(), true, src, dst, T(1), 1);
    else
      pocketfft::c2c(shape, is, os, axes, !Inverse, src, dst, T(1), 1);
  };
  auto verify = [&] {
    if (std::memcmp(copy.data(), src, in_count * sizeof(Input)))
      throw std::runtime_error("input changed");
    double worst = 0;
    for (int row = 0; row < batch; ++row) {
      double err = 0, norm = 0;
      for (int j = row * ny; j < (row + 1) * ny; ++j) {
        std::complex<double> z = ref[j];
        err += std::norm(std::complex<double>(dst[j]) - z);
        norm += std::norm(z);
      }
      if (!(err < (single ? 1e-9 : 1e-22) * norm))
        throw std::runtime_error("numerical mismatch at length " +
                                 std::to_string(n));
      worst = std::max(worst, std::sqrt(err / norm));
    }
    return worst;
  };

  std::mt19937 rng(seed);
  std::uniform_real_distribution<T> random(-1, 1);
  std::array<double, 3> error{};
  int trials = n <= 16384 ? 16 : 5;
  for (int t = 0; t < trials; ++t) {
    for (int j = 0; j < in_count; j++) {
      if constexpr (Real && !Inverse)
        src[j] = random(rng);
      else
        src[j] = C{random(rng), random(rng)};
    }
    if (t == 0) {
      std::fill_n(src, in_count, Input{});
      for (int row = 0; row < batch; row++)
        src[nx * row + (2 * row + 1) % nx] = T(1);
    }
    if (t == 1)
      std::fill_n(src, in_count, Input{1});
    if constexpr (Real && Inverse) {
      // Generate valid Hermitian spectra, including odd-length transforms
      // whose last stored bin has a nonzero imaginary component.
      for (int row = 0; row < batch; row++) {
        src[row * nx].imag(T(0));
        if (n % 2 == 0)
          src[row * nx + n / 2].imag(T(0));
      }
    }
    std::copy_n(src, in_count, copy.data());
    fftw();
    std::copy_n(dst, out_count, ref.data());
    verify();
    auto compare = [&](auto fn, int which) {
      if constexpr (Real && Inverse)
        std::fill_n(dst, out_count, T(NAN));
      else
        std::fill_n(dst, out_count, C{NAN, NAN});
      fn();
      error[which] = std::max(error[which], verify());
    };
    compare(ours, 0);
    compare(mkl, 1);
    compare(pocket, 2);
  }
  double slow = std::max(
      {measure(ours, 3), measure(fftw, 3), measure(mkl, 3), measure(pocket, 3)});
  int reps = std::max(1, int(1500000 / std::max(1., slow)));
  using Order = std::array<int, 4>;
  std::vector<Order> orders;
  Order order = {0, 1, 2, 3};
  for (int i = 0; i < cycles; i++)
    do {
      orders.push_back(order);
    } while (std::next_permutation(order.begin(), order.end()));
  std::shuffle(orders.begin(), orders.end(), rng);
  std::vector<double> times[4], ratios[3];
  int wins[3]{};
  for (auto seq : orders) {
    double v[4];
    for (int k : seq) {
      v[k] = (k == 0   ? measure(ours, reps)
              : k == 1 ? measure(fftw, reps)
              : k == 2 ? measure(mkl, reps)
                       : measure(pocket, reps)) /
             batch;
      times[k].push_back(v[k]);
    }
    for (int k = 0; k < 3; k++) {
      ratios[k].push_back(v[0] / v[k + 1]);
      wins[k] += v[0] < v[k + 1];
    }
  }
  printf("%s%s,%d,%d,%s,%zu,%d,%d", Inverse ? "i" : "",
         Real ? (single ? "r32" : "r64") : (single ? "c64" : "c128"), n, batch,
         plan.backend(), orders.size(), reps, trials);
  for (auto &v : times)
    printf(",%.3f", median(v));
  for (auto &v : ratios)
    printf(",%.6f", median(v));
  for (int k : wins)
    printf(",%d", k);
  for (double e : error)
    printf(",%.6g", e);
  puts("");
  fflush(stdout);
  if constexpr (single)
    fftwf_destroy_plan(fp);
  else
    fftw_destroy_plan(fp);
}
} // namespace

int main(int argc, char **argv) try {
  if (argc < 5)
    throw std::runtime_error("usage: compare [i]c128|[i]c64|[i]r64|[i]r32 batch "
                             "cycles length [length ...]");
  const std::string type = argv[1];
  int batch = std::stoi(argv[2]), cycles = std::stoi(argv[3]);
  if (batch < 1 || batch > 65536 || cycles < 1 || cycles > 100)
    throw std::runtime_error("batch or cycles out of range");
  char version[512]{};
  MKL_Get_Version_String(version, sizeof(version));
  if (MKL_Get_Max_Threads() != 1)
    throw std::runtime_error("use sequential MKL");
  constexpr int seed = 47;
  printf("# %s, one thread\n# %s / %s MEASURE\n# PocketFFT cache=1, "
         "single-thread\n# seed %d\n",
         version, fftw_version, fftwf_version, seed);
  puts("kind,n,batch,backend,blocks,reps,trials,whatthefft_ns,fftw_ns,mkl_ns,"
       "pocketfft_ns,vs_fftw,vs_mkl,vs_pocketfft,wins_fftw,wins_mkl,wins_pocketfft,"
       "whatthefft_l2,mkl_l2,pocketfft_l2");
  for (int i = 4; i < argc; i++) {
    int n = std::stoi(argv[i]);
    if (n < 1 || n > WTFFT_MAX_LENGTH || 1LL * batch * n > (1 << 25))
      throw std::runtime_error("length out of range");
    if (type == "ic128")
      run<double, false, true>(n, batch, cycles, seed);
    else if (type == "ir64")
      run<double, true, true>(n, batch, cycles, seed);
    else if (type == "ic64")
      run<float, false, true>(n, batch, cycles, seed);
    else if (type == "ir32")
      run<float, true, true>(n, batch, cycles, seed);
    else if (type == "c128")
      run<double, false>(n, batch, cycles, seed);
    else if (type == "r64")
      run<double, true>(n, batch, cycles, seed);
    else if (type == "c64")
      run<float, false>(n, batch, cycles, seed);
    else if (type == "r32")
      run<float, true>(n, batch, cycles, seed);
    else
      throw std::runtime_error("unknown transform kind");
  }
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
