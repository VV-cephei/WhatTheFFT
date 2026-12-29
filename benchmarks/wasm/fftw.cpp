#include <cstdint>
#include <cstdlib>
#include <fftw3.h>
namespace {
void *in, *out;
int pt, ns, tt, sg;
fftw_plan dplan;
fftwf_plan fplan;
template <class T> void make(size_t n) {
  uint32_t seed = 123456789;
  auto x = static_cast<T *>(in);
  for (size_t i = 0; i < n / sizeof(T); i++) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    x[i] = T(int32_t(seed)) / T(2147483648.);
  }
}
template <class T> void norm() {
  auto y = static_cast<T *>(out);
  T d = T(1) / T(ns);
  for (int j = 0; j < (tt == 2 ? ns : ns * 2); j++)
    y[j] *= d;
}
} // namespace
extern "C" int setup(int n, int t, int p, int sign) {
  if (in && ns == n && tt == t && pt == p && sg == sign)
    return 0;
  if (dplan) {
    fftw_destroy_plan(dplan);
    dplan = nullptr;
  }
  if (fplan) {
    fftwf_destroy_plan(fplan);
    fplan = nullptr;
  }
  if (in) {
    fftw_free(in);
    fftw_free(out);
  }
  size_t size = p * (t == 1 ? n : t == 2 ? (n / 2 + 1) * 2 : 2 * n);
  in = fftw_malloc(size);
  out = fftw_malloc(p * (t == 2 ? n : t == 1 ? (n / 2 + 1) * 2 : 2 * n));
  if (!in || !out)
    return -2;
#ifdef MEASURE
  constexpr unsigned flags = FFTW_MEASURE | FFTW_PRESERVE_INPUT;
#else
  constexpr unsigned flags = FFTW_ESTIMATE | FFTW_PRESERVE_INPUT;
#endif
  if (p == 4) {
    auto x = (fftwf_complex *)in, y = (fftwf_complex *)out;
    if (!t)
      fplan = fftwf_plan_dft_1d(n, x, y, sign, flags);
    if (t == 1)
      fplan = fftwf_plan_dft_r2c_1d(n, (float *)in, y, flags);
    if (t == 2)
      fplan = fftwf_plan_dft_c2r_1d(n, x, (float *)out, flags);
    make<float>(size);
  } else {
    auto x = (fftw_complex *)in, y = (fftw_complex *)out;
    if (!t)
      dplan = fftw_plan_dft_1d(n, x, y, sign, flags);
    if (t == 1)
      dplan = fftw_plan_dft_r2c_1d(n, (double *)in, y, flags);
    if (t == 2)
      dplan = fftw_plan_dft_c2r_1d(n, x, (double *)out, flags);
    make<double>(size);
  }
  if (!fplan && !dplan)
    return -1;
  ns = n;
  tt = t;
  pt = p;
  sg = sign;
  return 1;
}
extern "C" double loops(int repeats) {
  if (fplan)
    for (int j = 0; j < repeats; j++) {
      fftwf_execute(fplan);
      if (sg == 1)
        norm<float>();
    }
  else
    for (int j = 0; j < repeats; j++) {
      fftw_execute(dplan);
      if (sg == 1)
        norm<double>();
    }
  return pt == 4 ? static_cast<float *>(out)[ns / 2]
                 : static_cast<double *>(out)[ns / 2];
}
