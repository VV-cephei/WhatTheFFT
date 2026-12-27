#include "../probe.hpp"
#include <cmath>
#include <opencv2/core.hpp>

template <class T>
void test(int h, int w, bool rows, int format, bool timing, bool roi = false,
          bool inplace = false, int nonzero = 0) {
  constexpr int depth = sizeof(T) == 4 ? CV_32F : CV_64F;
  int channels = format == 0 ? 2 : 1;
  cv::Mat data(h, w + int(roi), CV_MAKETYPE(depth, channels));
  cv::Mat x = data.colRange(0, w), y, z;
  cv::RNG rng(42);
  rng.fill(x, cv::RNG::UNIFORM, -1, 1);
  if (nonzero)
    x.rowRange(nonzero, h).setTo(0);
  const int flags = rows ? cv::DFT_ROWS : 0;
  auto run = [&] {
    if (inplace)
      x.copyTo(y);
    cv::dft(inplace ? y : x, y, flags | (format == 1 ? cv::DFT_COMPLEX_OUTPUT : 0),
            nonzero);
  };
  run();
  probe::capture(y.ptr<T>(), y.total() * y.channels());
  cv::idft(y, z, flags | cv::DFT_SCALE | (format == 1 ? cv::DFT_REAL_OUTPUT : 0));
  probe::capture(z.ptr<T>(), z.total() * z.channels());
  double err = cv::norm(x, z, cv::NORM_L2) / cv::norm(x, cv::NORM_L2);
  if (!(err < (sizeof(T) == 4 ? 2e-5 : 2e-11))) {
    std::fprintf(stderr, "roundtrip failed, %dx%d format %d, rows %d, error %g\n", h,
                 w, format, rows, err);
    throw std::runtime_error("OpenCV DFT round trip");
  }
  if (!timing)
    return;
  auto ns = probe::median_ns(run, std::max(1, 65536 / (h * w)));
  std::printf("f%zu,%s,%s,%d,%d,%.3f,%.6g\n", sizeof(T) * 8, rows ? "rows" : "2d",
              format == 0   ? "complex"
              : format == 1 ? "real-full"
                            : "real-ccs",
              h, w, ns, err);
}

template <class T> void sweep() {
  auto lengths = probe::extra_lengths();
  if (!lengths.empty()) {
    for (int w : lengths)
      for (int fmt : {0, 1, 2}) {
        test<T>(63, w, false, fmt, true);
        test<T>(17, w, true, fmt, true);
      }
    return;
  }
  for (int fmt : {0, 1, 2}) {
    for (int w : {7, 8, 15, 16, 30, 31})
      for (int h : {1, 5, 6})
        for (bool rows : {false, true})
          test<T>(h, w, rows, fmt, false);
    test<T>(19, 31, false, fmt, false, true);
    test<T>(15, 16, false, fmt, false, false, false, 8);
    if (fmt != 1)
      test<T>(19, 32, false, fmt, false, false, true);
    for (int w : {64, 256, 480, 512, 1024})
      test<T>(w, w, false, fmt, true);
    for (int w : {480, 1024, 4096})
      test<T>(64, w, true, fmt, true);
  }
}
int main() {
  cv::setNumThreads(1);
  std::puts("precision,axes,format,height,width,median_ns,roundtrip_l2");
  sweep<float>();
  sweep<double>();
}
