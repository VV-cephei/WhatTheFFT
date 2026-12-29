#define POCKETFFT_CACHE_SIZE 1
#define POCKETFFT_NO_MULTITHREADING
#include <cstdint>
#include <cstdlib>
#include <pocketfft_hdronly.h>

namespace {
void *in, *out;
int pt, ns, tt, sg;
pocketfft::shape_t shape, axes;
pocketfft::stride_t real_stride, complex_stride;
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
template <class T> void execute() {
  const T scale = sg == 1 ? T(1.0 / ns) : T(1);
  using c = std::complex<T>;
  if (tt == 0)
    pocketfft::c2c(shape, complex_stride, complex_stride, axes, sg == -1,
                   static_cast<c *>(in), static_cast<c *>(out), scale, 1);
  else if (tt == 1)
    pocketfft::r2c(shape, real_stride, complex_stride, size_t{0}, true,
                   static_cast<T *>(in), static_cast<c *>(out), scale, 1);
  else
    pocketfft::c2r(shape, complex_stride, real_stride, size_t{0}, false,
                   static_cast<c *>(in), static_cast<T *>(out), scale, 1);
}
} // namespace
extern "C" int setup(int n, int t, int p, int sign) {
  if (in && ns == n && tt == t && pt == p && sg == sign)
    return 0;
  free(in);
  free(out);
  shape = {size_t(n)};
  axes = {0};
  real_stride = {p};
  complex_stride = {2 * p};
  size_t size = p * (t == 1 ? n : t == 2 ? (n / 2 + 1) * 2 : 2 * n);
  in = malloc(size);
  out = malloc(p * (t == 2 ? n : t == 1 ? (n / 2 + 1) * 2 : 2 * n));
  if (!in || !out)
    return -2;
  if (p == 4)
    make<float>(size);
  else
    make<double>(size);
  ns = n;
  tt = t;
  pt = p;
  sg = sign;
  return 1;
}
extern "C" double loops(int repeats) {
  if (pt == 4)
    for (int j = 0; j < repeats; j++)
      execute<float>();
  else
    for (int j = 0; j < repeats; j++)
      execute<double>();
  return pt == 4 ? static_cast<float *>(out)[ns / 2]
                 : static_cast<double *>(out)[ns / 2];
}
