#include "../kernel.hpp"
#include "plan.hpp"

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
} // namespace wtfft
