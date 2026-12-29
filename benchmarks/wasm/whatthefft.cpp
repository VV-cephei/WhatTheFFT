#include "whatthefft.h"
#include <cstdint>
#include <cstdlib>

namespace {
wtfft_plan *plan;
void *in, *out;
int pt, ns, tt, sg;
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
} // namespace
extern "C" int setup(int n, int t, int p, int sign) {
  if (plan && ns == n && tt == t && pt == p && sg == sign)
    return 0;
  if (plan) {
    wtfft_destroy(plan);
    free(in);
    free(out);
  }
  plan = wtfft_create(n, wtfft_kind(t), wtfft_precision(p), sign,
                      sign == 1 ? 1. / n : 1.);
  if (!plan)
    return -1;
  auto size = wtfft_input_bytes(plan);
  in = malloc(size);
  out = malloc(wtfft_output_bytes(plan));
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
  for (int j = 0; j < repeats; j++)
    if (wtfft_execute(plan, in, out))
      return -1.0e30;
  return pt == 4 ? static_cast<float *>(out)[ns / 2]
                 : static_cast<double *>(out)[ns / 2];
}
