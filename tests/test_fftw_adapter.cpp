#include <cmath>
#include <stdexcept>
#include <vector>
#include <whatthefft/compat/fftw3.h>

static void require(bool ok) {
  if (!ok)
    throw std::runtime_error("FFTW source adapter");
}

// KSPACE plans are created with null buffers and executed on consecutive
// in-place rows via the new-array API.
static void test_pencils() {
  int n = 45;
  auto f = fftw_plan_many_dft(1, &n, 3, nullptr, &n, 1, n, nullptr, &n, 1, n,
                              FFTW_FORWARD, FFTW_ESTIMATE);
  auto b = fftw_plan_many_dft(1, &n, 3, nullptr, &n, 1, n, nullptr, &n, 1, n,
                              FFTW_BACKWARD, FFTW_ESTIMATE);
  auto x = fftw_alloc_complex(3 * n);
  require(f && b && x);
  for (int j = 0; j < 3 * n; j++) {
    x[j][0] = j;
    x[j][1] = 1;
  }
  fftw_execute_dft(f, x, x);
  fftw_execute_dft(b, x, x);
  for (int j = 0; j < 3 * n; j++)
    require(std::abs(x[j][0] / n - j) < 1e-10 && std::abs(x[j][1] / n - 1) < 1e-10);
  fftw_free(x);
  fftw_destroy_plan(b);
  fftw_destroy_plan(f);
}

// GNU Radio reserves a full row for each compact spectrum.
static void test_sdr() {
  int n = 480;
  auto x = fftwf_alloc_real(n * 3);
  auto h = fftwf_alloc_complex(n * 3);
  require(x && h);
  auto f = fftwf_plan_many_dft_r2c(1, &n, 3, x, nullptr, 1, n, h, nullptr, 1, n,
                                   FFTW_MEASURE);
  auto b = fftwf_plan_many_dft_c2r(1, &n, 3, h, nullptr, 1, n, x, nullptr, 1, n,
                                   FFTW_MEASURE);
  require(f && b);
  for (int i = 0; i < 3 * n; i++) {
    x[i] = (i % 23) * .125f;
    h[i][0] = -123;
    h[i][1] = 0;
  }
  fftwf_execute(f);
  for (int j = 0; j < 3; j++)
    require(h[n * j + n - 1][0] == -123);
  fftwf_execute(b);
  for (int i = 0; i < 3 * n; i++)
    require(std::abs(x[i] / n - (i % 23) * .125f) < 3e-6f);
  fftwf_destroy_plan(f);
  fftwf_destroy_plan(b);
  fftwf_free(x);
  fftwf_free(h);
}

// The ocean simulation uses an unnormalized 2D compact-to-real transform.
static void test_grid() {
  constexpr int h = 64, w = 128;
  auto bins = fftw_alloc_complex(h * (w / 2 + 1));
  std::vector<double> x(h * w);
  auto f = fftw_plan_dft_r2c_2d(h, w, x.data(), bins, FFTW_ESTIMATE);
  auto b = fftw_plan_dft_c2r_2d(h, w, bins, x.data(), FFTW_ESTIMATE);
  require(f && b && bins);
  for (int i = 0; i < h * w; i++)
    x[i] = std::sin(i * .017);
  fftw_execute(f);
  fftw_execute(b);
  for (int i = 0; i < h * w; i++)
    require(std::abs(x[i] / (h * w) - std::sin(i * .017)) < 1e-12);
  fftw_destroy_plan(f);
  fftw_destroy_plan(b);
  fftw_free(bins);
}

static void test_padded_batched_spectra() {
  int n = 315, count = 17;
  auto x = fftwf_alloc_real(n * count);
  auto y = fftwf_alloc_complex(n * count);
  require(x && y);
  for (int i = 0; i < n * count; i++) {
    x[i] = float(i % 37) - 18.0f;
    y[i][0] = 71;
    y[i][1] = -12;
  }
  auto f = fftwf_plan_many_dft_r2c(1, &n, count, x, nullptr, 1, n, y, nullptr, 1, n,
                                   FFTW_ESTIMATE);
  auto b = fftwf_plan_many_dft_c2r(1, &n, count, y, nullptr, 1, n, x, nullptr, 1, n,
                                   FFTW_ESTIMATE);
  require(f && b);
  fftwf_execute(f);
  fftwf_execute(b);
  for (int i = 0; i < n * count; i++) {
    require(std::abs(x[i] / n - (float(i % 37) - 18.0f)) < 2e-5f);
    if (i % n > n / 2)
      require(y[i][0] == 71 && y[i][1] == -12);
  }
  errno = 0;
  fftwf_execute_dft_r2c(f, reinterpret_cast<float *>(y), y);
  require(errno == EINVAL);
  fftwf_destroy_plan(f);
  fftwf_destroy_plan(b);
  fftwf_free(x);
  fftwf_free(y);
}

int main() {
  test_pencils();
  test_sdr();
  test_padded_batched_spectra();
  test_grid();
  int n = 8;
  require(!fftw_plan_many_dft(1, &n, 2, nullptr, nullptr, 2, n, nullptr, nullptr, 1,
                              n, -1, 0));
  require(!fftw_plan_dft_1d(n, nullptr, nullptr, 1, FFTW_WISDOM_ONLY));
  fftw_destroy_plan(nullptr);
}
