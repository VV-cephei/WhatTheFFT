#include "../kernel.hpp"
#include "plan.hpp"
#include "striped_real.hpp"

namespace wtfft {
namespace {
class VectorPlan final : public Kernel<double> {
  simd::Transform transform;

public:
  VectorPlan(int n, int sign, double scale) : transform(n, sign, scale) {}
  void run(const double *in, double *out) override { transform.execute(in, out); }
  const char *name() const noexcept override { return "avx2-fma"; }
};
} // namespace
KernelPtr<double> avx2_plan(int n, int sign, double scale) {
  return std::make_unique<VectorPlan>(n, sign, scale);
}
KernelPtr<double> striped_real_plan(int n, double scale) {
  // Keep the complex row length at 1024 until the height reaches
  // 1024. Larger transforms reuse the same column codelet.
  if (n == 1 << 19)
    return std::make_unique<simd::RealStrip<4, 4, 4, 4>>(n, scale);
  if (n == 1 << 20)
    return std::make_unique<simd::RealStrip<4, 8, 4, 4>>(n, scale);
  return std::make_unique<simd::RealStrip<4, 4, 4, 4, 4>>(n, scale);
}
} // namespace wtfft
