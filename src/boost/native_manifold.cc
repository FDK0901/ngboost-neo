#include "boost/native_manifold.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <mutex>

#include "core/parallel.h"
#include "numerics/lapack.h"
#include "numerics/reduce.h"

namespace ngb {

namespace {
constexpr intp kRowChunk = 4096;
}

void SolveRows(const double* metric, double* grad, intp n, intp k, int n_threads,
               std::vector<intp>* singular, bool exact) {
  std::mutex mu;
  const int threads = (exact && !lapack::ParallelCallsScale()) ? 1 : n_threads;
  ParallelFor(n, threads, kRowChunk, [&](intp b, intp e) {
    std::vector<double> a(static_cast<size_t>(k * k));
    std::vector<intp> ipiv(static_cast<size_t>(k));
    std::vector<intp> bad;
    for (intp i = b; i < e; i++) {
      const double* mi = metric + i * k * k;
      // NumPy hands LAPACK the matrix in column-major order.
      for (intp r = 0; r < k; r++)
        for (intp c = 0; c < k; c++) a[static_cast<size_t>(r + c * k)] = mi[r * k + c];
      const intp info = exact ? lapack::Gesv(k, a.data(), grad + i * k, ipiv.data())
                              : lapack::GenericGesv(k, a.data(), grad + i * k, ipiv.data());
      if (info != 0) bad.push_back(i);
    }
    if (!bad.empty()) {
      std::lock_guard<std::mutex> lock(mu);
      singular->insert(singular->end(), bad.begin(), bad.end());
    }
  });
  std::sort(singular->begin(), singular->end());
}

void NaturalGradient(const double* metric, double* grad, intp n, intp k, int n_threads, bool exact) {
  std::vector<intp> singular;
  SolveRows(metric, grad, n, k, n_threads, &singular, exact);
  if (singular.empty()) return;
  // A singular matrix leaves the right-hand side untouched (dgesv does not
  // solve, and the self-contained solver checks before it substitutes), so
  // grad still holds the raw gradient for these rows.
  std::vector<double> x(static_cast<size_t>(k));
  for (intp i : singular) {
    const intp info = exact ? lapack::PinvApply(k, metric + i * k * k, grad + i * k, x.data())
                            : lapack::GenericPinvApply(k, metric + i * k * k, grad + i * k, x.data());
    if (info != 0) throw LinAlgError("SVD did not converge");
    std::memcpy(grad + i * k, x.data(), sizeof(double) * static_cast<size_t>(k));
  }
}

bool MonteCarloMetric(const DistKernel& kernel, const double* params, intp n, LegacyRandom* rng, int n_threads,
                      bool exact, double* out) {
  constexpr intp kSamples = 100;
  const intp k = kernel.n_params(), kk = k * k, dim = kernel.sample_dim();
  std::fill(out, out + n * kk, -0.0);
  std::atomic<bool> ok{true};
  // adds the draws y (one per row) of the rows [b, e)
  auto accumulate = [&](const double* y, intp b, intp e, double* grad) {
    Targets t;
    t.y = y;
    t.y_dim = dim;
    kernel.DScore(params + b * k, t, e - b, grad);
    for (intp i = b; i < e; i++) {
      const double* g = grad + (i - b) * k;
      double* m = out + i * kk;
      for (intp r = 0; r < k; r++)
        for (intp c = 0; c < k; c++) m[r * k + c] += g[r] * g[c];
    }
  };
  if (exact) {
    // as many draws at a time as fit in 32 MB
    const intp batch = std::max<intp>(1, std::min<intp>(kSamples, (intp{4} << 20) / std::max<intp>(1, n * dim)));
    std::vector<double> y(static_cast<size_t>(batch * n * dim));
    for (intp s = 0; s < kSamples; s += batch) {
      const intp m = std::min(batch, kSamples - s);
      for (intp q = 0; q < m; q++)
        if (!kernel.Sample(params, n, rng, y.data() + q * n * dim)) return false;
      ParallelFor(n, n_threads, 256, [&](intp b, intp e) {
        std::vector<double> grad(static_cast<size_t>((e - b) * k));
        for (intp q = 0; q < m; q++) accumulate(y.data() + (q * n + b) * dim, b, e, grad.data());
      });
    }
  } else {
    constexpr intp kBlock = 1024;
    const std::uint32_t seed = rng->bits.NextU32();
    ParallelFor((n + kBlock - 1) / kBlock, n_threads, 1, [&](intp first, intp last) {
      std::vector<double> y(static_cast<size_t>(kBlock * dim)), grad(static_cast<size_t>(kBlock * k));
      for (intp block = first; block < last; block++) {
        const intp b = block * kBlock, e = std::min(n, b + kBlock);
        LegacyRandom own(seed + static_cast<std::uint32_t>(block));
        for (intp s = 0; s < kSamples; s++) {
          if (!kernel.Sample(params + b * k, e - b, &own, y.data())) {
            ok = false;
            return;
          }
          accumulate(y.data(), b, e, grad.data());
        }
      }
    });
  }
  if (!ok) return false;
  for (intp i = 0; i < n * kk; i++) out[i] = std::isfinite(out[i] / 100.0) ? out[i] / 100.0 : 0.0;
  for (intp i = 0; i < n; i++)
    for (intp j = 0; j < k; j++) out[i * kk + j * k + j] += 1e-8;
  return true;
}

void NativeManifold::SetTargets(int token, const TargetStore& t) {
  if (static_cast<size_t>(token) >= targets_.size()) targets_.resize(static_cast<size_t>(token) + 1);
  targets_[static_cast<size_t>(token)] = t;
}

void NativeManifold::Gather(const DataRef& data, const RowSet& rows, Gathered* g) const {
  const TargetStore& s = targets_.at(static_cast<size_t>(data.token));
  g->t.y_dim = s.y_dim;
  if (rows.idx == nullptr) {
    g->t.y = s.y;
    g->t.label = s.label;
    g->t.event = s.event;
    return;
  }
  if (s.y != nullptr) {
    g->y.resize(static_cast<size_t>(rows.n * s.y_dim));
    for (intp i = 0; i < rows.n; i++)
      std::memcpy(g->y.data() + i * s.y_dim, s.y + rows.idx[i] * s.y_dim,
                  sizeof(double) * static_cast<size_t>(s.y_dim));
    g->t.y = g->y.data();
  }
  if (s.label != nullptr) {
    g->label.resize(static_cast<size_t>(rows.n));
    for (intp i = 0; i < rows.n; i++) g->label[static_cast<size_t>(i)] = s.label[rows.idx[i]];
    g->t.label = g->label.data();
  }
  if (s.event != nullptr) {
    g->event.resize(static_cast<size_t>(rows.n));
    for (intp i = 0; i < rows.n; i++) g->event[static_cast<size_t>(i)] = s.event[rows.idx[i]];
    g->t.event = g->event.data();
  }
}

namespace {

// A view of the targets for the row range [b, e).
Targets Slice(const Targets& t, intp b) {
  Targets s = t;
  if (t.y != nullptr) s.y = t.y + b * t.y_dim;
  if (t.label != nullptr) s.label = t.label + b;
  if (t.event != nullptr) s.event = t.event + b;
  return s;
}

}  // namespace

template <class F>
void NativeManifold::Rows(intp n, int threads, F&& f) {
  constexpr int kErrors = FE_OVERFLOW | FE_DIVBYZERO | FE_INVALID;
  ParallelFor(n, threads, kRowChunk, [&](intp b, intp e) {
    std::feclearexcept(kErrors);
    f(b, e);
    if (std::fetestexcept(kErrors) != 0 && !kernel_->monte_carlo()) fp_error_ = true;
  });
}

double NativeManifold::TotalScore(const DataRef& data, const RowSet& rows, const double* params,
                                  const double* weights) {
  Gathered g;
  Gather(data, rows, &g);
  const intp n = rows.n, k = kernel_->n_params();
  std::vector<double> score(static_cast<size_t>(n));
  Rows(n, KernelThreads(), [&](intp b, intp e) {
    kernel_->Score(params + b * k, Slice(g.t, b), e - b, score.data() + b);
  });
  if (weights == nullptr) return NpMean(score.data(), n);
  // np.average: sum(score * w) / sum(w)
  double scl = NpSum(weights, n);
  if (scl == 0.0) throw ZeroWeightError();
  for (intp i = 0; i < n; i++) score[static_cast<size_t>(i)] *= weights[i];
  return NpSum(score.data(), n) / scl;
}

void NativeManifold::ScoreSums(const DataRef& data, const RowSet& rows, const double* params,
                               const double* weights, double* num, double* den) {
  Gathered g;
  Gather(data, rows, &g);
  const intp n = rows.n, k = kernel_->n_params();
  std::vector<double> score(static_cast<size_t>(n));
  Rows(n, KernelThreads(), [&](intp b, intp e) {
    kernel_->Score(params + b * k, Slice(g.t, b), e - b, score.data() + b);
  });
  if (weights == nullptr) {
    *num = NpSum(score.data(), n);
    *den = static_cast<double>(n);
    return;
  }
  for (intp i = 0; i < n; i++) score[static_cast<size_t>(i)] *= weights[i];
  *num = NpSum(score.data(), n);
  *den = NpSum(weights, n);
}

void NativeManifold::Grad(const DataRef& data, const RowSet& rows, const double* params,
                          bool natural, double* out) {
  Gathered g;
  Gather(data, rows, &g);
  const intp n = rows.n, k = kernel_->n_params();
  if (natural && !exact_) {
    std::atomic<bool> closed{true};
    Rows(n, KernelThreads(), [&](intp b, intp e) {
      if (closed && !kernel_->Natural(params + b * k, Slice(g.t, b), e - b, out + b * k)) closed = false;
    });
    if (closed) return;
  }
  const int threads = KernelThreads();
  Rows(n, threads, [&](intp b, intp e) {
    kernel_->DScore(params + b * k, Slice(g.t, b), e - b, out + b * k);
  });
  if (!natural) return;
  std::vector<double> metric(static_cast<size_t>(n * k * k));
  if (kernel_->monte_carlo() && !exact_) {
    // Where bits do not have to be the reference's: the metric the samples
    // estimate, exactly, if the kernel can compute it for all these rows.
    std::atomic<bool> computed{true};
    Rows(n, KernelThreads(), [&](intp b, intp e) {
      if (computed && !kernel_->ExpectedMetric(params + b * k, e - b, metric.data() + b * k * k)) computed = false;
    });
    if (computed) {
      NaturalGradient(metric.data(), out, n, k, n_threads_, false);
      return;
    }
  }
  if (kernel_->monte_carlo()) {
    if (!random_.load) throw std::logic_error("no random stream for the sampled metric");
    LegacyRandom rng;
    random_.load(&rng);
    // a single row is refused: the reference's sample() squeezes it to a scalar
    if ((random_.fallback && exact_ && n < 2) || !MonteCarloMetric(*kernel_, params, n, &rng, KernelThreads(), exact_ || kernel_->serial(), metric.data())) {
      if (!random_.fallback) throw std::invalid_argument("the distribution cannot be sampled at these parameters");
      random_.fallback(data, rows, params, natural, out);
      return;
    }
    random_.store(rng);
    NaturalGradient(metric.data(), out, n, k, n_threads_, exact_);
    return;
  }
  Rows(n, threads, [&](intp b, intp e) {
    kernel_->Metric(params + b * k, e - b, metric.data() + b * k * k);
  });
  NaturalGradient(metric.data(), out, n, k, n_threads_, exact_);
}

}  // namespace ngb
