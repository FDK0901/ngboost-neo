// The CPU kernels for the row formulas of dist/rows.h: one loop over rows.
#include <memory>

#include "dist/kernel.h"
#include "dist/kernels_decl.h"
#include "dist/rows.h"
#include "dist/scipy_compat.h"

namespace ngb {
namespace {

template <class Row>
class RowKernel final : public DistKernel {
 public:
  explicit RowKernel(const Row& row) : row_(row) {}
  intp n_params() const override { return row_.n_params(); }
  void Score(const double* p, const Targets& t, intp n, double* out) const override {
    const intp k = row_.n_params();
    for (intp i = 0; i < n; i++) out[i] = row_.Score(p + i * k, At(t, i));
  }
  void DScore(const double* p, const Targets& t, intp n, double* out) const override {
    const intp k = row_.n_params();
    for (intp i = 0; i < n; i++) row_.DScore(p + i * k, At(t, i), out + i * k);
  }
  void Metric(const double* p, intp n, double* out) const override {
    const intp k = row_.n_params();
    for (intp i = 0; i < n; i++) row_.Metric(p + i * k, out + i * k * k);
  }

  bool Natural(const double* p, const Targets& t, intp n, double* out) const override {
    if constexpr (rows::HasNatural<Row>::value) {
      const intp k = row_.n_params();
      bool ok = true;
      for (intp i = 0; i < n; i++) ok = row_.Natural(p + i * k, At(t, i), out + i * k) && ok;
      return ok;
    }
    return false;
  }

 private:
  static rows::RowT At(const Targets& t, intp i) {
    rows::RowT r;
    r.yv = t.y != nullptr ? t.y + i * t.y_dim : nullptr;
    r.y = t.y != nullptr ? *r.yv : 0.0;
    r.label = t.label != nullptr ? t.label[i] : 0;
    r.event = t.event != nullptr ? static_cast<int>(t.event[i]) : 1;
    return r;
  }
  Row row_;
};

struct MakeHostKernel {
  std::unique_ptr<DistKernel>* out;
  template <class Row>
  void operator()(const Row& row) const {
    *out = std::make_unique<RowKernel<Row>>(row);
  }
};

// HalfNormal for float32 targets, which NumPy squares in float32. (Not part of
// dist/rows.h: only the exact mode needs it, and that runs on the CPU.)
struct HalfNormalSingle : rows::HalfNormalLog<HostMath> {
  void DScore(const double* p, const rows::RowT& t, double* out) const {
    const double scale = HostMath::Exp(p[0]);
    const double y2 = static_cast<double>(static_cast<float>(t.y * t.y));
    out[0] = (scale * scale - y2) / (scale * scale);
  }
};

}  // namespace

std::unique_ptr<DistKernel> MakeRowKernel(const KernelSpec& spec) {
  if (spec.dist == "HalfNormal" && spec.score == "LogScore" && !spec.censored && spec.param == 32.0)
    return std::make_unique<RowKernel<HalfNormalSingle>>(HalfNormalSingle());
  std::unique_ptr<DistKernel> kernel;
  rows::VisitRow<HostMath>(spec, MakeHostKernel{&kernel});
  return kernel;
}

}  // namespace ngb
