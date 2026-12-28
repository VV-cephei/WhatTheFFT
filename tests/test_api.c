#include "whatthefft.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define CHECK(test)                                                                 \
  do {                                                                              \
    if (!(test)) {                                                                  \
      fprintf(stderr, "Failed at %d: %s\n", __LINE__, #test);                       \
      return 1;                                                                     \
    }                                                                               \
  } while (0)

int main(void) {
  int bad_shape[] = {65536, 65536};
  CHECK(wtfft_batch_width(NULL) == 0);
  CHECK(!wtfft_create(0, WTFFT_C2C, WTFFT_F64, 1, 1) && errno == EINVAL);
  CHECK(!wtfft_create(32, WTFFT_C2C, WTFFT_F64, 0, 1) && errno == EINVAL);
  CHECK(!wtfft_create(16, WTFFT_C2C, WTFFT_F64, 1, NAN) && errno == EINVAL);
  CHECK(!wtfft_create(16, WTFFT_R2C, WTFFT_F32, 1, 1) && errno == EINVAL);
  CHECK(!wtfft_create(16, WTFFT_C2R, WTFFT_F32, -1, 1) && errno == EINVAL);
  CHECK(!wtfft_create(16, WTFFT_H2R, WTFFT_F32, 1, 1) && errno == EINVAL);
  CHECK(!wtfft_create(16, WTFFT_R2H, WTFFT_F32, -1, 1) && errno == EINVAL);
  CHECK(!wtfft_create_nd(1, NULL, WTFFT_C2C, WTFFT_F32, 1, 1) && errno == EINVAL);
  CHECK(!wtfft_create_nd(2, bad_shape, WTFFT_C2C, WTFFT_F32, 1, 1) &&
        errno == EINVAL);
  CHECK(!wtfft_create_r2r(1, WTFFT_DCT_I, WTFFT_F64, -1, 1, 0) && errno == EINVAL);
  CHECK(!wtfft_create_r2r(3, WTFFT_DST_II, WTFFT_F32, 0, 1, 0) && errno == EINVAL);
  CHECK(!wtfft_create_r2r(4, WTFFT_DCT_III, WTFFT_F64, 1, 1, 2) && errno == EINVAL);
  CHECK(!wtfft_create_r2r(8, WTFFT_DST_IV, WTFFT_F64, 1, NAN, 1) && errno == EINVAL);
  CHECK(!wtfft_create_r2r(WTFFT_MAX_LENGTH, WTFFT_DST_I, WTFFT_F64, 1, 1, 0) &&
        errno == EINVAL);
  {
    const int shape[] = {2, 3};
    const wtfft_basis bases[] = {WTFFT_DCT_II, WTFFT_DST_I};
    const double x[] = {1, 0, 0, 0, 0, 0};
    double y[6];
    CHECK(!wtfft_create_r2r_nd(2, shape, NULL, WTFFT_F64, -1, 1, 0) &&
          errno == EINVAL);
    CHECK(!wtfft_create_r2r_nd(2, NULL, bases, WTFFT_F64, -1, 1, 0) &&
          errno == EINVAL);
    CHECK(!wtfft_create_r2r_nd(2, bad_shape, bases, WTFFT_F64, 1, 1, 0) &&
          errno == EINVAL);
    wtfft_plan *p = wtfft_create_r2r_nd(2, shape, bases, WTFFT_F64, -1, 0.25, 0);
    CHECK(p && wtfft_execute(p, x, y) == 0);
    for (int j = 0; j < 2; j++)
      for (int k = 0; k < 3; k++)
        CHECK(fabs(y[3 * j + k] -
                   cos(j * acos(-1) / 4) * sin((k + 1) * acos(-1) / 4)) < 1e-12);
    wtfft_destroy(p);
  }
  {
    double samples[] = {1, 2, 3, 4};
    wtfft_plan *t =
        wtfft_create_r2r(4, WTFFT_DCT_II, WTFFT_F64, WTFFT_FORWARD, 1, 0);
    CHECK(t && wtfft_input_bytes(t) == sizeof(samples) &&
          wtfft_output_bytes(t) == sizeof(samples));
    CHECK(wtfft_execute(t, samples, samples) == 0 && fabs(samples[0] - 20) < 1e-12);
    wtfft_destroy(t);
  }
  enum { n = 128 };
  double x[2 * n + 1] = {0}, y[2 * n];
  x[2] = 1;
  wtfft_plan *p = wtfft_create(n, WTFFT_C2C, WTFFT_F64, WTFFT_FORWARD, 1);
  CHECK(p && wtfft_backend(p) && wtfft_input_bytes(p) == sizeof(y));
  CHECK(wtfft_output_bytes(p) == sizeof(y));
  CHECK(wtfft_batch_width(p) >= 1);
  CHECK(wtfft_execute(p, (unsigned char *)x + 1, y) == EINVAL);
  CHECK(wtfft_execute(p, x, (unsigned char *)y + 1) == EINVAL);
  CHECK(wtfft_many(p, x, y, (size_t)PTRDIFF_MAX / sizeof(y) + 1) == EINVAL);
  CHECK(wtfft_many(p, x, x + 2 * n, 2) == EINVAL);
  CHECK(wtfft_many(p, x + 2 * n, x, 2) == EINVAL);
  CHECK(wtfft_many(p, NULL, NULL, 0) == 0);
  CHECK(wtfft_many_strided(p, NULL, NULL, 0, 0, 0) == 0);
  CHECK(wtfft_many_strided(NULL, x, y, 1, 0, 0) == EINVAL);
  CHECK(wtfft_many_strided(p, x, y, 2, 0, 0) == EINVAL);
  CHECK(wtfft_many_strided(p, x, y, 2, 1, sizeof(y)) == EINVAL);
  CHECK(wtfft_many_strided(p, x, y, 2, 0, sizeof(y) + 1) == EINVAL);
  CHECK(wtfft_many_strided(p, x, x, 2, 0, sizeof(y)) == EINVAL);
  CHECK(wtfft_many_strided(p, x, y, 2, SIZE_MAX - 7, sizeof(y)) == EINVAL);
  CHECK(wtfft_many_strided(p, x, y, SIZE_MAX, 0, sizeof(y)) == EINVAL);
  CHECK(wtfft_many_strided(p, x, x + 2 * n, 2, sizeof(y), sizeof(y)) == EINVAL);
  CHECK(wtfft_many_strided(p, x + 2 * n, x, 2, sizeof(y), sizeof(y)) == EINVAL);
  CHECK(wtfft_many_strided(p, x, y, 1, 0, 0) == 0);
  CHECK(y[0] == 1 && y[1] == 0);
  CHECK(wtfft_many(p, x, y, SIZE_MAX) == EINVAL);
  CHECK(wtfft_execute(NULL, x, y) == EINVAL);
  CHECK(wtfft_execute(p, NULL, y) == EINVAL);
  CHECK(wtfft_execute(p, x, x + 1) == EINVAL);
  CHECK(wtfft_execute(p, x + 1, x) == EINVAL);
  CHECK(wtfft_execute(p, x, y) == 0);
  wtfft_destroy(p);
  wtfft_destroy(NULL);
  for (int k = 0; k < n; ++k) {
    double t = -2 * acos(-1.0) * k / n;
    CHECK(fabs(y[2 * k] - cos(t)) < 1e-12 && fabs(y[2 * k + 1] - sin(t)) < 1e-12);
  }
  return 0;
}
