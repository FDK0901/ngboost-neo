// include/ngboost.h: every function catches all exceptions and turns them into a
// code and a message.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "api/estimator.h"
#include "api/internal.h"
#include "boost/native_manifold.h"
#include "collective/communicator.h"
#include "core/device.h"
#include "core/parallel.h"
#include "dist/start.h"
#include "numerics/lapack.h"

using ngb::intp;
using ngb::api::Dataset;
using ngb::api::Error;
using ngb::api::Estimator;

struct ngb_dataset {
  std::unique_ptr<Dataset> d;
};
struct ngb_options {
  ngb::api::Options o;
};
struct ngb_model {
  std::unique_ptr<Estimator> e;
};
struct ngb_tracker {
  std::unique_ptr<ngb::Hub> hub;
};
struct ngb_dist {
  ngb::api::DistSpec d;
  ngb::KernelSpec spec;
  std::unique_ptr<ngb::DistKernel> kernel;
};

namespace {

thread_local std::string g_error;

int Fail(int code, const std::string& what) {
  g_error = what;
  return code;
}

template <class F>
int Guard(F&& f) {
  try {
    f();
    return NGB_OK;
  } catch (const Error& e) {
    return Fail(e.code, e.what());
  } catch (const std::invalid_argument& e) {
    return Fail(NGB_INVALID, e.what());
  } catch (const std::exception& e) {
    return Fail(NGB_RUNTIME, e.what());
  } catch (...) {
    return Fail(NGB_RUNTIME, "unknown error");
  }
}

template <class T>
T* Need(T* p, const char* name) {
  if (p == nullptr) throw Error(NGB_INVALID, std::string("the argument '") + name + "' is NULL");
  return p;
}
void NeedRows(const Dataset& d, int64_t n) {
  if (n != d.n) throw Error(NGB_INVALID, "expected one value per row of the dataset");
}

int Threads(const Estimator& e) { return ngb::api::DefaultThreads(e.options); }

template <class T>
void SetTarget(ngb_dataset* data, const T* y, int64_t n, int64_t dim) {
  Dataset& d = *Need(data, "data")->d;
  Need(y, "y");
  NeedRows(d, n);
  if (dim < 1) throw Error(NGB_INVALID, "y_dim must be at least 1");
  std::vector<double> values(static_cast<size_t>(n * dim));
  for (size_t i = 0; i < values.size(); i++) {
    values[i] = static_cast<double>(y[i]);
    if (!std::isfinite(values[i])) throw Error(NGB_INVALID, "the targets contain a non-finite value");
  }
  d.y = std::move(values);
  d.y_dim = dim;
}

int64_t CopyLoss(const std::vector<double>& v, double* out, int64_t capacity) {
  const int64_t n = static_cast<int64_t>(v.size());
  if (out != nullptr) std::copy(v.begin(), v.begin() + std::max<int64_t>(0, std::min(n, capacity)), out);
  return n;
}

int FromBytes(const std::string& bytes, const ngb_distribution* dist, const ngb_learner* learner, ngb_model** out) {
  auto e = Estimator::Load(bytes, dist, learner);
  *out = new ngb_model{std::move(e)};
  return NGB_OK;
}

struct File {
  explicit File(const char* path, const char* mode) : f(std::fopen(path, mode)) {
    if (f == nullptr) throw Error(NGB_IO, std::string("cannot open ") + path + ": " + std::strerror(errno));
  }
  ~File() {
    if (f != nullptr) std::fclose(f);
  }
  std::FILE* f;
};

ngb_dist* NewDist(const ngb::api::DistSpec& d) {
  auto out = std::make_unique<ngb_dist>();
  out->d = d;
  out->spec = ngb::api::ToKernelSpec(d, true);
  out->kernel = ngb::MakeKernel(out->spec);
  if (!out->kernel) throw Error(NGB_INVALID, "no kernel for the distribution " + d.name);
  return out.release();
}

// Targets of the distribution functions, in the kernel's form.
struct DistTargets {
  std::vector<std::int64_t> label;
  std::vector<std::uint8_t> events;
  ngb::Targets t;
  DistTargets(const ngb_dist& dist, const double* y, const std::uint8_t* event, intp n) {
    Need(y, "y");
    t.y = y;
    if (ngb::api::KindOf(dist.d) == ngb::api::TargetKind::kVector) t.y_dim = dist.d.size;
    if (ngb::api::KindOf(dist.d) == ngb::api::TargetKind::kLabel) {
      for (intp i = 0; i < n; i++) {
        if (!(y[i] >= 0 && y[i] < static_cast<double>(dist.spec.size)) || y[i] != std::floor(y[i]))
          throw Error(NGB_INVALID, "a target is not a class number");
        label.push_back(static_cast<std::int64_t>(y[i]));
      }
      t.label = label.data();
    }
    if (dist.spec.censored) {
      if (event == nullptr) {
        events.assign(static_cast<size_t>(n), 1);
        event = events.data();
      }
      t.event = event;
    } else if (event != nullptr) {
      throw Error(NGB_INVALID, dist.d.name + " does not take censored targets");
    }
  }
};

}  // namespace

extern "C" {

const char* ngb_last_error(void) { return g_error.c_str(); }
const char* ngb_version(void) { return NGB_VERSION; }

int ngb_device_available(const char* device) {
  int yes = 0;
  Guard([&] {
    const std::string problem = ngb::DeviceProblem(ngb::ParseDevice(Need(device, "device")));
    if (!problem.empty()) throw Error(NGB_INVALID, problem);
    yes = 1;
  });
  return yes;
}

int ngb_use_blas(const char* path) {
  return Guard([&] {
    Need(path, "library_path");
#if !defined(__APPLE__)
    struct Scheme {
      const char *gesv, *gesdd, *gemm, *gemv, *dot;
      bool ilp64;
    };
    const Scheme schemes[] = {
        {"scipy_dgesv_64_", "scipy_dgesdd_64_", "scipy_cblas_dgemm64_", "scipy_cblas_dgemv64_", "scipy_cblas_ddot64_", true},
        {"dgesv_64_", "dgesdd_64_", "cblas_dgemm64_", "cblas_dgemv64_", "cblas_ddot64_", true},
        {"scipy_dgesv_", "scipy_dgesdd_", "scipy_cblas_dgemm", "scipy_cblas_dgemv", "scipy_cblas_ddot", false},
        {"dgesv_", "dgesdd_", "cblas_dgemm", "cblas_dgemv", "cblas_ddot", false},
    };
    for (const Scheme& s : schemes)
      if (ngb::lapack::BindLibrary(path, s.gesv, s.gesdd, s.gemm, s.gemv, s.dot, s.ilp64)) return;
    throw Error(NGB_INVALID, std::string("no usable BLAS and LAPACK in ") + path);
#endif
  });
}

/* ---- random numbers ---- */

int ngb_rng_new(uint32_t seed, ngb_rng** out) {
  return Guard([&] { *Need(out, "out") = new ngb_rng(seed); });
}
void ngb_rng_free(ngb_rng* rng) { delete rng; }
double ngb_rng_uniform(ngb_rng* rng) { return rng->stream->Uniform(); }
double ngb_rng_normal(ngb_rng* rng, double mean, double sd) { return rng->stream->Normal(mean, sd); }
double ngb_rng_gamma(ngb_rng* rng, double shape, double scale) {
  return shape >= 0 ? scale * rng->stream->StandardGamma(shape) : NAN;
}
double ngb_rng_beta(ngb_rng* rng, double a, double b) { return a > 0 && b > 0 ? rng->stream->Beta(a, b) : NAN; }
int64_t ngb_rng_binomial(ngb_rng* rng, int64_t n, double p) {
  return n >= 0 && p >= 0 && p <= 1 ? rng->stream->Binomial(n, p) : -1;
}
int64_t ngb_rng_poisson(ngb_rng* rng, double mean) {
  return mean >= 0 && mean < 9e18 ? rng->stream->Poisson(mean) : -1;
}

/* ---- data ---- */

int ngb_dataset_dense(const double* x, int64_t n, int64_t p, ngb_dataset** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    *out = new ngb_dataset{Dataset::Dense(Need(x, "x"), nullptr, n, p)};
  });
}
int ngb_dataset_dense_f32(const float* x, int64_t n, int64_t p, ngb_dataset** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    *out = new ngb_dataset{Dataset::Dense(nullptr, Need(x, "x"), n, p)};
  });
}
int ngb_dataset_csr(const int64_t* indptr, const int64_t* indices, const double* values, int64_t n, int64_t p,
                    ngb_dataset** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    if (n > 0 && Need(indptr, "indptr")[n] > 0) {
      Need(indices, "indices");
      Need(values, "values");
    }
    *out = new ngb_dataset{Dataset::Csr(indptr, indices, values, n, p)};
  });
}
int ngb_dataset_set_target(ngb_dataset* data, const double* y, int64_t n, int64_t dim) {
  return Guard([&] { SetTarget(data, y, n, dim); });
}
int ngb_dataset_set_target_f32(ngb_dataset* data, const float* y, int64_t n, int64_t dim) {
  return Guard([&] { SetTarget(data, y, n, dim); });
}
int ngb_dataset_set_event(ngb_dataset* data, const uint8_t* event, int64_t n) {
  return Guard([&] {
    Dataset& d = *Need(data, "data")->d;
    NeedRows(d, n);
    Need(event, "event");
    for (int64_t i = 0; i < n; i++)
      if (event[i] > 1) throw Error(NGB_INVALID, "events have to be 0 or 1");
    d.event.assign(event, event + n);
  });
}
int ngb_dataset_set_weight(ngb_dataset* data, const double* weight, int64_t n) {
  return Guard([&] {
    Dataset& d = *Need(data, "data")->d;
    NeedRows(d, n);
    Need(weight, "weight");
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
      if (!(weight[i] >= 0 && std::isfinite(weight[i]))) throw Error(NGB_INVALID, "weights have to be finite and >= 0");
      sum += weight[i];
    }
    if (!(sum > 0)) throw Error(NGB_INVALID, "all weights are 0");
    d.weight.assign(weight, weight + n);
  });
}
int64_t ngb_dataset_rows(const ngb_dataset* data) { return data == nullptr ? 0 : data->d->n; }
int64_t ngb_dataset_features(const ngb_dataset* data) { return data == nullptr ? 0 : data->d->p; }
int64_t ngb_dataset_target_dim(const ngb_dataset* data) { return data == nullptr ? 0 : data->d->y_dim; }
void ngb_dataset_free(ngb_dataset* data) { delete data; }

/* ---- options ---- */

int ngb_options_new(ngb_options** out) {
  return Guard([&] { *Need(out, "out") = new ngb_options(); });
}
int ngb_options_set(ngb_options* options, const char* key, const char* value) {
  return Guard([&] { Need(options, "options")->o.Set(Need(key, "key"), Need(value, "value")); });
}
void ngb_options_free(ngb_options* options) { delete options; }

/* ---- models ---- */

int ngb_train(const ngb_options* options, const ngb_dataset* train, const ngb_dataset* val, const ngb_distribution* dist,
              const ngb_learner* learner, const ngb_callbacks* callbacks, ngb_model** out) {
  std::unique_ptr<Estimator> e;
  int code = Guard([&] {
    *Need(out, "out") = nullptr;
    e = ngb::api::NewEstimator(options == nullptr ? ngb::api::Options() : options->o, dist, learner);
    e->Fit(*Need(train, "train")->d, val == nullptr ? nullptr : val->d.get(), callbacks);
  });
  if (e && (code == NGB_OK || code == NGB_DIVERGED || (code == NGB_CALLBACK && !e->model.init_params.empty()))) {
    const int stored = Guard([&] { *out = new ngb_model{std::move(e)}; });
    if (stored != NGB_OK) code = stored;
  }
  return code;
}
int ngb_model_continue(ngb_model* model, int64_t n_estimators, const ngb_dataset* train, const ngb_dataset* val,
                       const ngb_callbacks* callbacks) {
  return Guard([&] {
    Estimator& e = *Need(model, "model")->e;
    e.options.Set("n_estimators", std::to_string(n_estimators));
    e.Fit(*Need(train, "train")->d, val == nullptr ? nullptr : val->d.get(), callbacks);
  });
}
void ngb_model_free(ngb_model* model) { delete model; }

int64_t ngb_model_n_params(const ngb_model* m) { return m == nullptr ? 0 : m->e->model.n_params(); }
int64_t ngb_model_n_features(const ngb_model* m) { return m == nullptr ? 0 : m->e->n_features; }
int64_t ngb_model_n_iterations(const ngb_model* m) {
  return m == nullptr ? 0 : static_cast<int64_t>(m->e->model.iterations.size());
}
int64_t ngb_model_target_dim(const ngb_model* m) { return m == nullptr ? 0 : m->e->y_dim; }
int64_t ngb_model_n_classes(const ngb_model* m) {
  return m == nullptr || m->e->custom_dist ? 0 : ngb::api::Classes(m->e->dist);
}
int64_t ngb_model_best_iteration(const ngb_model* m) { return m != nullptr && m->e->has_best ? m->e->best_iteration : -1; }
int ngb_model_on_device(const ngb_model* m) { return m != nullptr && m->e->on_device; }
int64_t ngb_model_train_loss(const ngb_model* m, double* out, int64_t capacity) {
  return m == nullptr ? 0 : CopyLoss(m->e->train_loss, out, capacity);
}
int64_t ngb_model_val_loss(const ngb_model* m, double* out, int64_t capacity) {
  return m == nullptr ? 0 : CopyLoss(m->e->val_loss, out, capacity);
}
int ngb_model_init_params(const ngb_model* m, double* out) {
  return Guard([&] {
    const auto& p = Need(m, "model")->e->model.init_params;
    std::copy(p.begin(), p.end(), Need(out, "out"));
  });
}

int ngb_model_predict_params(const ngb_model* m, const ngb_dataset* data, int64_t max_iter, double* out) {
  return Guard([&] {
    const Estimator& e = *Need(m, "model")->e;
    e.PredictParams(*Need(data, "data")->d, max_iter, Threads(e), Need(out, "out"));
  });
}
int ngb_model_predict(const ngb_model* m, const ngb_dataset* data, int64_t max_iter, double* out) {
  return Guard([&] {
    const Estimator& e = *Need(m, "model")->e;
    const Dataset& d = *Need(data, "data")->d;
    Need(out, "out");
    const intp k = e.model.n_params();
    std::vector<double> params(static_cast<size_t>(d.n * k));
    e.PredictParams(d, max_iter, Threads(e), params.data());
    if (e.custom_dist || ngb::api::KindOf(e.dist) != ngb::api::TargetKind::kLabel)
      return e.Mean(params.data(), d.n, out);
    const size_t classes = static_cast<size_t>(ngb::api::Classes(e.dist));
    std::vector<double> prob(static_cast<size_t>(d.n) * classes);
    ngb::api::ClassProbabilities(e.dist, params.data(), d.n, prob.data());
    for (size_t i = 0; i < static_cast<size_t>(d.n); i++) {
      const double* row = prob.data() + i * classes;
      out[i] = static_cast<double>(std::max_element(row, row + classes) - row);
    }
  });
}
int ngb_model_predict_proba(const ngb_model* m, const ngb_dataset* data, int64_t max_iter, double* out) {
  return Guard([&] {
    const Estimator& e = *Need(m, "model")->e;
    const Dataset& d = *Need(data, "data")->d;
    if (e.custom_dist) throw Error(NGB_INVALID, "a custom distribution has no class probabilities");
    std::vector<double> params(static_cast<size_t>(d.n * e.model.n_params()));
    e.PredictParams(d, max_iter, Threads(e), params.data());
    ngb::api::ClassProbabilities(e.dist, params.data(), d.n, Need(out, "out"));
  });
}
int ngb_model_score(const ngb_model* m, const ngb_dataset* data, int64_t max_iter, double* out) {
  return Guard([&] {
    const Estimator& e = *Need(m, "model")->e;
    *Need(out, "out") = e.Score(*Need(data, "data")->d, max_iter, Threads(e));
  });
}
int ngb_model_feature_importances(const ngb_model* m, double* out) {
  return Guard([&] {
    if (!Need(m, "model")->e->FeatureImportances(Need(out, "out")))
      throw Error(NGB_INVALID, "only models made of trees have feature importances");
  });
}

int ngb_model_save(const ngb_model* m, const char* path) {
  return Guard([&] {
    const std::string bytes = Need(m, "model")->e->Save();
    File file(Need(path, "path"), "wb");
    const bool written = std::fwrite(bytes.data(), 1, bytes.size(), file.f) == bytes.size();
    const bool closed = std::fclose(file.f) == 0;
    file.f = nullptr;
    if (!written || !closed) throw Error(NGB_IO, std::string("cannot write ") + path);
  });
}
int ngb_model_load(const char* path, const ngb_distribution* dist, const ngb_learner* learner, ngb_model** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    File file(Need(path, "path"), "rb");
    std::string bytes;
    char buffer[65536];
    for (size_t n; (n = std::fread(buffer, 1, sizeof buffer, file.f)) > 0;) bytes.append(buffer, n);
    if (std::ferror(file.f)) throw Error(NGB_IO, std::string("cannot read ") + path);
    FromBytes(bytes, dist, learner, out);
  });
}
int ngb_model_to_bytes(const ngb_model* m, void* out, int64_t capacity, int64_t* size) {
  return Guard([&] {
    const std::string bytes = Need(m, "model")->e->Save();
    *Need(size, "size") = static_cast<int64_t>(bytes.size());
    if (out != nullptr && capacity >= *size) std::memcpy(out, bytes.data(), bytes.size());
  });
}
int ngb_model_from_bytes(const void* bytes, int64_t size, const ngb_distribution* dist, const ngb_learner* learner,
                         ngb_model** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    if (size < 0) throw Error(NGB_INVALID, "the size is negative");
    FromBytes(std::string(static_cast<const char*>(Need(bytes, "bytes")), static_cast<size_t>(size)), dist, learner, out);
  });
}

/* ---- distributed training ---- */

int ngb_tracker_start(int64_t n_workers, int port, int timeout_seconds, ngb_tracker** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    if (n_workers < 1 || n_workers > 1000000) throw Error(NGB_INVALID, "n_workers has to be at least 1");
    if (port < 0 || port > 65535) throw Error(NGB_INVALID, "the port is out of range");
    auto t = std::make_unique<ngb_tracker>();
    if (timeout_seconds < 0) throw Error(NGB_INVALID, "the timeout is negative");
    t->hub = std::make_unique<ngb::Hub>(static_cast<int>(n_workers), port, timeout_seconds == 0 ? 600 : timeout_seconds);
    *out = t.release();
  });
}
int ngb_tracker_port(const ngb_tracker* tracker) { return tracker == nullptr ? 0 : tracker->hub->port(); }
int ngb_tracker_wait(ngb_tracker* tracker) {
  return Guard([&] {
    const std::string problem = Need(tracker, "tracker")->hub->Join();
    if (!problem.empty()) throw Error(NGB_RUNTIME, "the distributed fit failed: " + problem);
  });
}
void ngb_tracker_free(ngb_tracker* tracker) { delete tracker; }

/* ---- distributions ---- */

const char* ngb_distribution_names(void) {
  static const std::string names = [] {
    std::string s;
    for (const std::string& n : ngb::api::DistributionNames()) s += (s.empty() ? "" : ",") + n;
    return s;
  }();
  return names.c_str();
}
int ngb_dist_new(const ngb_options* options, ngb_dist** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    *out = NewDist(ngb::api::DistFromOptions(options == nullptr ? ngb::api::Options() : options->o));
  });
}
int ngb_model_dist(const ngb_model* m, ngb_dist** out) {
  return Guard([&] {
    *Need(out, "out") = nullptr;
    if (Need(m, "model")->e->custom_dist) throw Error(NGB_INVALID, "the model has a custom distribution");
    *out = NewDist(m->e->dist);
  });
}
void ngb_dist_free(ngb_dist* dist) { delete dist; }
int64_t ngb_dist_n_params(const ngb_dist* dist) { return dist == nullptr ? 0 : dist->kernel->n_params(); }

int64_t ngb_dist_n_classes(const ngb_dist* dist) { return dist == nullptr ? 0 : ngb::api::Classes(dist->d); }
int64_t ngb_dist_target_dim(const ngb_dist* dist) {
  return dist != nullptr && ngb::api::KindOf(dist->d) == ngb::api::TargetKind::kVector ? dist->d.size : 1;
}

int ngb_dist_fit(const ngb_dist* dist, const double* y, int64_t n, double* params) {
  return Guard([&] {
    const DistTargets t(*Need(dist, "dist"), y, nullptr, n);
    const ngb::StartingFit fit = ngb::FitMarginal(dist->spec, t.t, n, 1, dist->d.init_df);
    std::copy(fit.params.begin(), fit.params.end(), Need(params, "params"));
  });
}
int ngb_dist_score(const ngb_dist* dist, const double* params, const double* y, const uint8_t* event, int64_t n,
                   double* out) {
  return Guard([&] {
    const DistTargets t(*Need(dist, "dist"), y, event, n);
    dist->kernel->Score(Need(params, "params"), t.t, n, Need(out, "out"));
  });
}
int ngb_dist_d_score(const ngb_dist* dist, const double* params, const double* y, const uint8_t* event, int64_t n,
                     double* out) {
  return Guard([&] {
    const DistTargets t(*Need(dist, "dist"), y, event, n);
    dist->kernel->DScore(Need(params, "params"), t.t, n, Need(out, "out"));
  });
}
int ngb_dist_metric(const ngb_dist* dist, const double* params, int64_t n, ngb_rng* rng, double* out) {
  return Guard([&] {
    Need(params, "params");
    Need(out, "out");
    if (!Need(dist, "dist")->kernel->monte_carlo()) return dist->kernel->Metric(params, n, out);
    if (!ngb::MonteCarloMetric(*dist->kernel, params, n, Need(rng, "rng")->stream, 1, true, out))
      throw Error(NGB_INVALID, "the distribution cannot be sampled at these parameters");
  });
}
int ngb_dist_mean(const ngb_dist* dist, const double* params, int64_t n, double* out) {
  return Guard([&] { ngb::api::Mean(Need(dist, "dist")->d, Need(params, "params"), n, Need(out, "out")); });
}
int ngb_dist_proba(const ngb_dist* dist, const double* params, int64_t n, double* out) {
  return Guard([&] { ngb::api::ClassProbabilities(Need(dist, "dist")->d, Need(params, "params"), n, Need(out, "out")); });
}
int ngb_dist_cdf(const ngb_dist* dist, const double* params, const double* y, int64_t n, double* out) {
  return Guard([&] { ngb::api::Cdf(Need(dist, "dist")->d, Need(params, "params"), Need(y, "y"), n, Need(out, "out")); });
}
int ngb_dist_quantile(const ngb_dist* dist, const double* params, const double* q, int64_t n, double* out) {
  return Guard([&] { ngb::api::Quantile(Need(dist, "dist")->d, Need(params, "params"), Need(q, "q"), n, Need(out, "out")); });
}
int ngb_dist_sample(const ngb_dist* dist, const double* params, int64_t n, ngb_rng* rng, double* out) {
  return Guard([&] {
    ngb::api::Sample(Need(dist, "dist")->d, Need(params, "params"), n, Need(rng, "rng")->stream, Need(out, "out"));
  });
}

}  // extern "C"
