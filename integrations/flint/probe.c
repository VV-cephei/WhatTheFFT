#define _POSIX_C_SOURCE 200809L
#include "whatthefft_gr.h"
#include <math.h>
#include <stdio.h>
#include <time.h>

static int compare(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
#define PAIRS 16
static double middle(double *v) {
  qsort(v, PAIRS, sizeof(double), compare);
  return (v[PAIRS / 2 - 1] + v[PAIRS / 2]) / 2;
}
static double now(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts))
    abort();
  return ts.tv_sec * 1e9 + ts.tv_nsec;
}
static double error(d1c_srcptr x, d1c_srcptr y, ulong n) {
  double d = 0, s = 0;
  for (ulong i = 0; i < n; i++) {
    double re = x[i].re.d[0], im = x[i].im.d[0];
    double a = re - y[i].re.d[0], b = im - y[i].im.d[0];
    d += a * a + b * b;
    s += re * re + im * im;
  }
  return sqrt(d / s);
}
static void test(ulong n, gr_ctx_t ctx) {
  gr_dft_pre_t base;
  wtfft_gr_plan_t candidate;
  const char *planner = "auto";
  int status = gr_dft_precomp_init(base, n, GR_DFT_ALG_AUTO, 0, ctx);
  if (status != GR_SUCCESS) {
    fprintf(stderr,
            "FLINT auto planner returned %d for n=%lu, testing mixed radix\n",
            status, (unsigned long)n);
    gr_dft_precomp_clear(base);
    planner = "mixed";
    GR_MUST_SUCCEED(gr_dft_precomp_init(base, n, GR_DFT_ALG_MIXED, 0, ctx));
  }
  GR_MUST_SUCCEED(wtfft_gr_init(candidate, n, GR_DFT_ALG_AUTO, 0, ctx));
  if (!candidate->buffer)
    abort();
  d1c_ptr x = malloc(n * sizeof(d1c_struct)), y = malloc(n * sizeof(d1c_struct)),
          z = malloc(n * sizeof(d1c_struct));
  if (!x || !y || !z)
    abort();
  for (ulong i = 0; i < n; i++) {
    x[i].re.d[0] = sin(0.8 * i) + cos(0.1 * i * i);
    x[i].im.d[0] = cos(0.006 * i * i);
  }
  for (int inv = 0; inv <= 1; inv++) {
    double a[PAIRS], b[PAIRS], ratios[PAIRS];
    for (int k = -2; k < PAIRS; k++) {
      for (int order = 0; order < 2; order++) {
        int use_fft = (order + (k + 2)) % 2;
        ulong reps = 1 + (use_fft ? 32768 : 1024) / n;
        double start = now();
        status = GR_SUCCESS;
        for (ulong j = 0; j < reps; j++) {
          if (use_fft)
            status |= wtfft_gr_apply(z, x, candidate, inv);
          else if (inv)
            status |= gr_dft_inverse_precomp(y, x, base, ctx);
          else
            status |= gr_dft_precomp(y, x, base, ctx);
        }
        double elapsed = now() - start;
        if (status != GR_SUCCESS)
          abort();
        if (k >= 0)
          (use_fft ? b : a)[k] = elapsed / reps;
      }
      if (k >= 0)
        ratios[k] = b[k] / a[k];
    }
    double err = error(y, z, n);
    GR_MUST_SUCCEED(wtfft_gr_apply(z, z, candidate, !inv));
    double roundtrip = error(x, z, n);
    if (!(err < 2e-10 && roundtrip < 2e-12)) {
      fprintf(stderr, "failed n=%lu inv=%d error=%.5g roundtrip=%.5g\n",
              (unsigned long)n, inv, err, roundtrip);
      abort();
    }
    printf("%s,%lu,%s,%d,%.3f,%.3f,%.8f,%.5g,%.5g\n", inv ? "inverse" : "forward",
           (unsigned long)n, planner, PAIRS, middle(a), middle(b), middle(ratios),
           err, roundtrip);
    fflush(stdout);
  }
  free(x);
  free(y);
  free(z);
  wtfft_gr_clear(candidate);
  gr_dft_precomp_clear(base);
}

int main(int argc, char **argv) {
  gr_ctx_t ctx;
  wtfft_gr_plan_t p;
  // Assert the exact and higher-precision paths cannot hit a double FFT.
  gr_ctx_init_fmpz(ctx);
  GR_MUST_SUCCEED(wtfft_gr_init(p, 2, GR_DFT_ALG_AUTO, 0, ctx));
  if (p->buffer)
    abort();
  wtfft_gr_clear(p);
  gr_ctx_clear(ctx);
  for (int i = 0; i < 2; i++) {
    GR_MUST_SUCCEED(
        gr_ctx_init_dfloat(ctx, i ? 2 : 1, DFLOAT_COMPLEX | (i ? 0 : DFLOAT_BALL)));
    GR_MUST_SUCCEED(wtfft_gr_init(p, 2, GR_DFT_ALG_AUTO, 0, ctx));
    if (p->buffer)
      abort();
    wtfft_gr_clear(p);
    gr_ctx_clear(ctx);
  }
  GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, DFLOAT_COMPLEX));
  puts("task,n,planner,pairs,stock_ns,wtfft_ns,paired_ratio,relative_l2,roundtrip_"
       "l2");
  if (argc > 1) {
    for (int i = 1; i < argc; i++) {
      char *end;
      ulong n = strtoul(argv[i], &end, 10);
      if (*end || n == 0 || n > WTFFT_MAX_LENGTH)
        return 2;
      test(n, ctx);
    }
  } else {
    ulong lengths[] = {16, 64, 240, 256, 480, 1024, 4096, 8192, 16384, 65536};
    for (size_t i = 0; i < sizeof(lengths) / sizeof(*lengths); i++)
      test(lengths[i], ctx);
  }
  gr_ctx_clear(ctx);
  flint_cleanup();
  return 0;
}
