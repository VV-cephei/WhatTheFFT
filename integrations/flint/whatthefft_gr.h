#ifndef WHATTHEFFT_GR_H
#define WHATTHEFFT_GR_H
// A caller-side adapter for FLINT's precomputed generic DFT with default
// roots. Each plan belongs to one worker. No changes to FLINT are required.
#include <flint/dfloat.h>
#include <flint/gr.h>
#include <flint/gr_dft.h>
#include <stdlib.h>
#include <whatthefft.h>

typedef struct {
  gr_dft_pre_t ordinary;
  gr_ctx_struct *ctx;
  wtfft_plan *forward, *inverse;
  double *buffer;
  ulong length;
} wtfft_gr_plan_struct;
typedef wtfft_gr_plan_struct wtfft_gr_plan_t[1];

static inline int wtfft_gr_init(wtfft_gr_plan_t p, ulong n, int algorithm, int flags,
                                gr_ctx_t ctx) {
  p->ctx = ctx;
  p->length = n;
  p->buffer = NULL;
  p->forward = NULL;
  p->inverse = NULL;
  // d1c stores one ordinary double per component. All balls, extended
  // precision numbers, exact rings and custom layouts stay with FLINT.
  if (ctx->which_ring == GR_CTX_DFLOAT_COMPLEX && DFLOAT_CTX_N(ctx) == 1 &&
      !DFLOAT_CTX_STRONG(ctx) && !DFLOAT_CTX_FAST(ctx) &&
      algorithm == GR_DFT_ALG_AUTO && !flags && n > 0 && n <= WTFFT_MAX_LENGTH) {
    p->forward = wtfft_create((int)n, WTFFT_C2C, WTFFT_F64, -1, 1.0);
    p->inverse = wtfft_create((int)n, WTFFT_C2C, WTFFT_F64, 1, 1.0 / n);
    if (p->forward && p->inverse) {
      p->buffer = (double *)malloc(2 * n * sizeof(double));
      if (p->buffer)
        return GR_SUCCESS;
    }
    wtfft_destroy(p->forward);
    wtfft_destroy(p->inverse);
    p->forward = p->inverse = NULL;
  }
  return gr_dft_precomp_init(p->ordinary, n, algorithm, flags, ctx);
}

static inline int wtfft_gr_apply(gr_ptr result, gr_srcptr data, wtfft_gr_plan_t p,
                                 int inverse) {
  if (!p->buffer)
    return inverse ? gr_dft_inverse_precomp(result, data, p->ordinary, p->ctx)
                   : gr_dft_precomp(result, data, p->ordinary, p->ctx);
  // Explicit field access avoids relying on structure padding, and supports
  // the ordinary in-place gr_dft case.
  d1c_srcptr src = (d1c_srcptr)data;
  d1c_ptr dst = (d1c_ptr)result;
  for (ulong i = 0; i < p->length; i++) {
    p->buffer[2 * i] = src[i].re.d[0];
    p->buffer[2 * i + 1] = src[i].im.d[0];
  }
  if (wtfft_execute(inverse ? p->inverse : p->forward, p->buffer, p->buffer))
    return GR_UNABLE;
  for (ulong i = 0; i < p->length; i++) {
    dst[i].re.d[0] = p->buffer[2 * i];
    dst[i].im.d[0] = p->buffer[2 * i + 1];
  }
  return GR_SUCCESS;
}

static inline void wtfft_gr_clear(wtfft_gr_plan_t p) {
  if (!p->buffer)
    gr_dft_precomp_clear(p->ordinary);
  else {
    wtfft_destroy(p->forward);
    wtfft_destroy(p->inverse);
    free(p->buffer);
  }
}
#endif
