#ifndef WHATTHEFFT_H
#define WHATTHEFFT_H
#include <stddef.h>

#if defined(_WIN32) && defined(WTFFT_SHARED)
#ifdef WTFFT_BUILD
#define WTFFT_API __declspec(dllexport)
#else
#define WTFFT_API __declspec(dllimport)
#endif
#elif defined(__GNUC__)
#define WTFFT_API __attribute__((visibility("default")))
#else
#define WTFFT_API
#endif
#ifdef __cplusplus
#define WTFFT_NOEXCEPT noexcept
extern "C" {
#else
#define WTFFT_NOEXCEPT
#endif

typedef struct wtfft_plan wtfft_plan;
typedef enum { WTFFT_C2C, WTFFT_R2C, WTFFT_C2R, WTFFT_H2R, WTFFT_R2H } wtfft_kind;
typedef enum { WTFFT_F32 = 4, WTFFT_F64 = 8 } wtfft_precision;
typedef enum {
  WTFFT_DCT_I = 1,
  WTFFT_DCT_II,
  WTFFT_DCT_III,
  WTFFT_DCT_IV,
  WTFFT_DST_I,
  WTFFT_DST_II,
  WTFFT_DST_III,
  WTFFT_DST_IV
} wtfft_basis;
enum {
  WTFFT_FORWARD = -1,
  WTFFT_BACKWARD = 1,
  WTFFT_MAX_RANK = 32,
  WTFFT_MAX_LENGTH = 16777216
};

/* Natural frequency order. The exponent is sign * 2*pi*i*j*k/n per axis.
 * Scale is applied once per whole transform. Use sign = -1, scale = 1 for
 * a forward FFT, +1 and 1/product(shape) for its normalized inverse.
 * For real transforms supply the full REAL shape in both directions.
 * R2C and H2R require sign -1. C2R and R2H require +1. H2R accepts
 * compact Hermitian input and returns a real spectrum. R2H takes a real
 * spectrum and returns compact Hermitian output. The compact dimension
 * is always the last axis. Plans copy shape and own scratch.
 * Creation returns NULL and sets errno to EINVAL or ENOMEM on failure. */
WTFFT_API wtfft_plan *wtfft_create(int n, wtfft_kind kind, wtfft_precision precision,
                                   int sign, double scale) WTFFT_NOEXCEPT;
WTFFT_API wtfft_plan *wtfft_create_nd(int rank, const int *shape, wtfft_kind kind,
                                      wtfft_precision precision, int sign,
                                      double scale) WTFFT_NOEXCEPT;
/* One real row of n scalars on each side, including in-place execution.
 * Use sign -1 for the named basis or +1 for its unscaled inverse partner.
 * To invert a scale-one forward plan, set inverse scale to 1/(2*n),
 * except 1/(2*n-2) for DCT-I or 1/(2*n+2) for DST-I. DCT-I needs n >= 2.
 * Set orthogonalize to 1 to apply endpoint weights in both directions,
 * or 0 for the ordinary unweighted conventions. This is separate from scale.
 * Type I and odd type IV require the extended FFT length to fit MAX_LENGTH. */
WTFFT_API wtfft_plan *wtfft_create_r2r(int n, wtfft_basis basis,
                                       wtfft_precision precision, int sign,
                                       double scale,
                                       int orthogonalize) WTFFT_NOEXCEPT;
/* Separable real transforms. Supply one basis per axis. The overall
 * scale applies once. Both arrays have product(shape) real scalars. */
WTFFT_API wtfft_plan *wtfft_create_r2r_nd(int rank, const int *shape,
                                          const wtfft_basis *bases,
                                          wtfft_precision precision, int sign,
                                          double scale,
                                          int orthogonalize) WTFFT_NOEXCEPT;
WTFFT_API void wtfft_destroy(wtfft_plan *plan) WTFFT_NOEXCEPT;

/* Contiguous row-major arrays of float or double. Each complex sample is
 * two consecutive scalars (real, imaginary). The compact spectrum replaces
 * the last dimension n with n/2 + 1 complex values. Sizes are bytes per
 * transform, excluding in-place padding. */
WTFFT_API size_t wtfft_input_bytes(const wtfft_plan *plan) WTFFT_NOEXCEPT;
WTFFT_API size_t wtfft_output_bytes(const wtfft_plan *plan) WTFFT_NOEXCEPT;
/* Preferred number of independent 1-D transforms per SIMD group. Batches
 * of any size are valid. Returns one for single-row execution, zero for NULL. */
WTFFT_API size_t wtfft_batch_width(const wtfft_plan *plan) WTFFT_NOEXCEPT;
WTFFT_API const char *wtfft_backend(const wtfft_plan *plan) WTFFT_NOEXCEPT;

/* One plan per concurrent execution. No allocations during execution.
 * Separate arrays preserve input. Exact in-place calls (input == output)
 * are supported. In-place rows with a compact complex side MUST have 2*(n/2 + 1)
 * scalar slots. Batch strides are the sizes above, or their maximum for in-place
 * use. Return 0 on success or EINVAL for invalid arguments or partial overlap. The
 * caller is responsible for buffer capacity and scalar alignment. */
WTFFT_API int wtfft_execute(wtfft_plan *plan, const void *input,
                            void *output) WTFFT_NOEXCEPT;
WTFFT_API int wtfft_many(wtfft_plan *plan, const void *input, void *output,
                         size_t count) WTFFT_NOEXCEPT;

/* As above, with byte distances between the starts of whole transforms.
 * Samples within a transform remain contiguous. Separate read-only input
 * frames may overlap, including distance zero. Output frames must not
 * overlap. The full input and output spans, including gaps, must be disjoint
 * or have the same base and distance with enough space for in-place rows.
 * Distances are ignored for fewer than two transforms. */
WTFFT_API int wtfft_many_strided(wtfft_plan *plan, const void *input, void *output,
                                 size_t count, size_t input_distance,
                                 size_t output_distance) WTFFT_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef WTFFT_NOEXCEPT
#endif
