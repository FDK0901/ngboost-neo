// K-class categorical distribution: ngboost/distns/categorical.py, for any
// number of classes (dist/rows.h has the same formulas for up to 100 classes,
// which is the form the CPU and the GPU share; this one serves the rest).
// params = logits of classes 1..K-1 (class 0 has logit 0).
#include <cmath>
#include <vector>

#include "dist/kernel.h"
#include "dist/kernels_decl.h"
#include "dist/scipy_compat.h"
#include "numerics/npmath.h"

namespace ngb {
namespace {

class CategoricalLogScore final : public DistKernel {
 public:
  explicit CategoricalLogScore(intp n_classes) : k_(n_classes) {}
  intp n_params() const override { return k_ - 1; }

  // scipy.special.softmax over (0, p_1, ..., p_{K-1}):
  //   exp(x - max(x)) / sum(exp(x - max(x))), the sum taken class by class.
  void Probs(const double* p, double* probs) const {
    const intp m = k_ - 1;
    double x_max = 0.0;
    bool nan = false;
    for (intp j = 0; j < m; j++) {
      if (std::isnan(p[j])) nan = true;
      if (p[j] > x_max) x_max = p[j];
    }
    if (nan) x_max = sp::kNaN;
    probs[0] = npmath::Exp(0.0 - x_max);
    double s = probs[0];
    for (intp j = 0; j < m; j++) {
      probs[j + 1] = npmath::Exp(p[j] - x_max);
      s = s + probs[j + 1];
    }
    for (intp j = 0; j < k_; j++) probs[j] = probs[j] / s;
  }

  void Score(const double* p, const Targets& t, intp n, double* out) const override {
    std::vector<double> probs(static_cast<size_t>(k_));
    for (intp i = 0; i < n; i++) {
      Probs(p + i * (k_ - 1), probs.data());
      out[i] = -npmath::Log(probs[static_cast<size_t>(t.label[i])]);
    }
  }
  void DScore(const double* p, const Targets& t, intp n, double* out) const override {
    const intp m = k_ - 1;
    std::vector<double> probs(static_cast<size_t>(k_));
    for (intp i = 0; i < n; i++) {
      Probs(p + i * m, probs.data());
      for (intp j = 0; j < m; j++)
        out[i * m + j] = probs[static_cast<size_t>(j + 1)] - (t.label[i] == j + 1 ? 1.0 : 0.0);
    }
  }
  void Metric(const double* p, intp n, double* out) const override {
    const intp m = k_ - 1;
    std::vector<double> probs(static_cast<size_t>(k_));
    for (intp i = 0; i < n; i++) {
      Probs(p + i * m, probs.data());
      double* fi = out + i * m * m;
      for (intp j = 0; j < m; j++)
        for (intp l = 0; l < m; l++)
          fi[j * m + l] = -(probs[static_cast<size_t>(j + 1)] * probs[static_cast<size_t>(l + 1)]);
      for (intp j = 0; j < m; j++) fi[j * m + j] += probs[static_cast<size_t>(j + 1)];
    }
  }

 private:
  intp k_;
};

}  // namespace

std::unique_ptr<DistKernel> MakeCategoricalKernel(const KernelSpec& spec) {
  if (spec.dist == "Categorical" && spec.score == "LogScore" && !spec.censored && spec.size >= 2)
    return std::make_unique<CategoricalLogScore>(spec.size);
  return nullptr;
}

}  // namespace ngb
