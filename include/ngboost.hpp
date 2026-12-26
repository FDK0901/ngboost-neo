// C++17 interface to libngboost: a header over the C functions of ngboost.h, so a
// program and the library may be built by different compilers. Errors are thrown
// as ngboost::Error; objects release themselves.
//
//   ngboost::Dataset train(x, n_rows, n_features);
//   train.target(y);
//   auto model = ngboost::Model::train({{"distribution", "Normal"}, {"n_estimators", 200}}, train);
//   std::vector<double> mean = model.predict(test);
//   std::vector<double> upper = model.distribution().quantile(model.predict_params(test), 0.95);
#pragma once

#include <cstdint>
#include <exception>
#include <functional>
#include <initializer_list>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "ngboost.h"

namespace ngboost {

struct Error : std::runtime_error {
  Error(int c, const std::string& what) : std::runtime_error(what), code(c) {}
  int code;  // NGB_INVALID, NGB_RUNTIME, ...
};

namespace detail {
inline void Check(int code) {
  if (code != NGB_OK) throw Error(code, ngb_last_error());
}
template <class T, void (*Free)(T*)>
struct Deleter {
  void operator()(T* p) const { Free(p); }
};
template <class T, void (*Free)(T*)>
using Handle = std::unique_ptr<T, Deleter<T, Free>>;
inline void Size(std::size_t got, std::size_t want, const char* what) {
  if (got != want)
    throw Error(NGB_INVALID, std::string(what) + ": expected " + std::to_string(want) + " values, got " + std::to_string(got));
}
}  // namespace detail

// The value of an option: text, a number or a bool.
class Value {
 public:
  Value(const char* s) : text_(s) {}
  Value(std::string s) : text_(std::move(s)) {}
  Value(bool b) : text_(b ? "true" : "false") {}
  template <class T, std::enable_if_t<std::is_arithmetic<T>::value && !std::is_same<T, bool>::value, int> = 0>
  Value(T v) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(17);
    out << v;
    text_ = out.str();
    // 1.0 stays a fraction, for the options where 1 is a count
    if (std::is_floating_point<T>::value && text_.find_first_of(".en") == std::string::npos) text_ += ".0";
  }
  const std::string& text() const { return text_; }

 private:
  std::string text_;
};

// Options by name; ngboost.h lists them.
class Options {
 public:
  Options() {
    ngb_options* o = nullptr;
    detail::Check(ngb_options_new(&o));
    h_.reset(o);
  }
  Options(std::initializer_list<std::pair<const char*, Value>> values) : Options() {
    for (const auto& kv : values) set(kv.first, kv.second);
  }
  Options& set(const std::string& key, const Value& value) {
    detail::Check(ngb_options_set(h_.get(), key.c_str(), value.text().c_str()));
    return *this;
  }
  const ngb_options* get() const { return h_.get(); }

 private:
  detail::Handle<ngb_options, ngb_options_free> h_;
};

// NumPy's legacy random stream.
class Rng {
 public:
  explicit Rng(std::uint32_t seed) {
    ngb_rng* r = nullptr;
    detail::Check(ngb_rng_new(seed, &r));
    h_.reset(r);
  }
  double uniform() { return ngb_rng_uniform(h_.get()); }
  double normal(double mean = 0, double sd = 1) { return ngb_rng_normal(h_.get(), mean, sd); }
  double gamma(double shape, double scale = 1) { return ngb_rng_gamma(h_.get(), shape, scale); }
  double beta(double a, double b) { return ngb_rng_beta(h_.get(), a, b); }
  std::int64_t binomial(std::int64_t n, double p) { return ngb_rng_binomial(h_.get(), n, p); }
  std::int64_t poisson(double mean) { return ngb_rng_poisson(h_.get(), mean); }
  ngb_rng* get() { return h_.get(); }

 private:
  detail::Handle<ngb_rng, ngb_rng_free> h_;
};

// Features, row-major, with their targets, events and weights.
class Dataset {
 public:
  Dataset(const double* x, std::int64_t n_rows, std::int64_t n_features) {
    ngb_dataset* d = nullptr;
    detail::Check(ngb_dataset_dense(x, n_rows, n_features, &d));
    h_.reset(d);
  }
  Dataset(const float* x, std::int64_t n_rows, std::int64_t n_features) {
    ngb_dataset* d = nullptr;
    detail::Check(ngb_dataset_dense_f32(x, n_rows, n_features, &d));
    h_.reset(d);
  }
  Dataset(const std::vector<double>& x, std::int64_t n_features) {
    if (n_features < 1 || x.size() % static_cast<std::size_t>(n_features) != 0)
      throw Error(NGB_INVALID, "the features are not a whole number of rows");
    *this = Dataset(x.data(), static_cast<std::int64_t>(x.size()) / n_features, n_features);
  }
  static Dataset csr(const std::vector<std::int64_t>& indptr, const std::vector<std::int64_t>& indices,
                     const std::vector<double>& values, std::int64_t n_features) {
    if (indptr.empty()) throw Error(NGB_INVALID, "indptr is empty");
    detail::Size(indices.size(), static_cast<std::size_t>(indptr.back()), "indices");
    detail::Size(values.size(), static_cast<std::size_t>(indptr.back()), "values");
    ngb_dataset* d = nullptr;
    detail::Check(ngb_dataset_csr(indptr.data(), indices.data(), values.data(),
                                  static_cast<std::int64_t>(indptr.size()) - 1, n_features, &d));
    Dataset out;
    out.h_.reset(d);
    return out;
  }
  Dataset& target(const std::vector<double>& y, std::int64_t y_dim = 1) {
    detail::Size(y.size(), static_cast<std::size_t>(rows() * y_dim), "target");
    detail::Check(ngb_dataset_set_target(h_.get(), y.data(), rows(), y_dim));
    return *this;
  }
  // 1: observed, 0: right-censored
  Dataset& event(const std::vector<std::uint8_t>& e) {
    detail::Size(e.size(), static_cast<std::size_t>(rows()), "event");
    detail::Check(ngb_dataset_set_event(h_.get(), e.data(), rows()));
    return *this;
  }
  Dataset& weight(const std::vector<double>& w) {
    detail::Size(w.size(), static_cast<std::size_t>(rows()), "weight");
    detail::Check(ngb_dataset_set_weight(h_.get(), w.data(), rows()));
    return *this;
  }
  std::int64_t rows() const { return ngb_dataset_rows(h_.get()); }
  std::int64_t features() const { return ngb_dataset_features(h_.get()); }
  const ngb_dataset* get() const { return h_.get(); }

 private:
  Dataset() = default;
  detail::Handle<ngb_dataset, ngb_dataset_free> h_;
};

// ---- custom code: derive from these. Exceptions thrown inside reach the caller
// of Model::train as they are.

struct Targets {
  const double* y;  // n_rows x y_dim
  std::int64_t y_dim;
  const std::uint8_t* event;  // null when nothing is censored
};

// A distribution with a scoring rule; ngboost.h describes the functions.
class Distribution {
 public:
  virtual ~Distribution() = default;
  virtual std::int64_t n_params() const = 0;
  virtual void fit(const Targets& t, std::int64_t n, double* params) = 0;
  virtual void score(const double* params, const Targets& t, std::int64_t n, double* out) = 0;
  virtual void d_score(const double* params, const Targets& t, std::int64_t n, double* out) = 0;
  // Return false where a function is not provided.
  virtual bool has_metric() const { return false; }
  virtual void metric(const double* /*params*/, std::int64_t /*n*/, double* /*out*/) {}
  virtual bool has_sample() const { return false; }
  virtual void sample(const double* /*params*/, std::int64_t /*n*/, ngb_rng* /*rng*/, double* /*out*/) {}
  virtual bool has_mean() const { return false; }
  virtual void mean(const double* /*params*/, std::int64_t /*n*/, double* /*out*/) {}
};

// A fitted base learner: x has one pointer per feature.
class FittedLearner {
 public:
  virtual ~FittedLearner() = default;
  virtual void predict(const float* const* x, std::int64_t n, std::int64_t n_features, double* out) const = 0;
  virtual std::string save() const { throw Error(NGB_INVALID, "this learner cannot be saved"); }
};
class Learner {
 public:
  virtual ~Learner() = default;
  virtual std::unique_ptr<FittedLearner> fit(std::int64_t parameter, const float* const* x, std::int64_t n,
                                             std::int64_t n_features, const double* target, const double* weight,
                                             std::uint32_t seed) = 0;
  virtual std::unique_ptr<FittedLearner> load(const std::string&) {
    throw Error(NGB_INVALID, "this learner cannot be loaded");
  }
};

namespace detail {

// What `user` points to: the user's object and the exception it threw last.
template <class T>
struct Shared {
  std::shared_ptr<T> object;
  std::exception_ptr error;
};

template <class T, class F>
int Call(void* user, F&& f) {
  auto* s = static_cast<Shared<T>*>(user);
  try {
    f(*s->object);
    return 0;
  } catch (...) {
    s->error = std::current_exception();
    return -1;
  }
}

inline ngb_distribution Table(Shared<Distribution>* s) {
  ngb_distribution d{};
  if (s->object == nullptr) return d;
  d.user = s;
  d.n_params = s->object->n_params();
  d.fit = [](void* u, const ngb_targets* t, std::int64_t n, double* p) {
    return Call<Distribution>(u, [&](Distribution& o) { o.fit({t->y, t->y_dim, t->event}, n, p); });
  };
  d.score = [](void* u, const double* p, const ngb_targets* t, std::int64_t n, double* out) {
    return Call<Distribution>(u, [&](Distribution& o) { o.score(p, {t->y, t->y_dim, t->event}, n, out); });
  };
  d.d_score = [](void* u, const double* p, const ngb_targets* t, std::int64_t n, double* out) {
    return Call<Distribution>(u, [&](Distribution& o) { o.d_score(p, {t->y, t->y_dim, t->event}, n, out); });
  };
  if (s->object->has_metric())
    d.metric = [](void* u, const double* p, std::int64_t n, double* out) {
      return Call<Distribution>(u, [&](Distribution& o) { o.metric(p, n, out); });
    };
  if (s->object->has_sample())
    d.sample = [](void* u, const double* p, std::int64_t n, ngb_rng* rng, double* out) {
      return Call<Distribution>(u, [&](Distribution& o) { o.sample(p, n, rng, out); });
    };
  if (s->object->has_mean())
    d.mean = [](void* u, const double* p, std::int64_t n, double* out) {
      return Call<Distribution>(u, [&](Distribution& o) { o.mean(p, n, out); });
    };
  return d;
}

inline ngb_learner Table(Shared<Learner>* s) {
  ngb_learner l{};
  if (s->object == nullptr) return l;
  l.user = s;
  l.fit = [](void* u, std::int64_t k, const float* const* x, std::int64_t n, std::int64_t p, const double* g,
             const double* w, std::uint32_t seed, void** out) {
    return Call<Learner>(u, [&](Learner& o) { *out = o.fit(k, x, n, p, g, w, seed).release(); });
  };
  l.predict = [](void* u, const void* f, const float* const* x, std::int64_t n, std::int64_t p, double* out) {
    return Call<Learner>(u, [&](Learner&) { static_cast<const FittedLearner*>(f)->predict(x, n, p, out); });
  };
  l.free_fitted = [](void*, void* f) { delete static_cast<FittedLearner*>(f); };
  l.save = [](void* u, const void* f, void (*write)(void*, const void*, std::int64_t), void* context) {
    return Call<Learner>(u, [&](Learner&) {
      const std::string bytes = static_cast<const FittedLearner*>(f)->save();
      write(context, bytes.data(), static_cast<std::int64_t>(bytes.size()));
    });
  };
  l.load = [](void* u, const void* bytes, std::int64_t n, void** out) {
    return Call<Learner>(u, [&](Learner& o) {
      *out = o.load(std::string(static_cast<const char*>(bytes), static_cast<std::size_t>(n))).release();
    });
  };
  return l;
}

}  // namespace detail

// ---- built-in distributions, as functions of the internal parameters -----------------

class Dist {
 public:
  explicit Dist(const Options& options) {
    ngb_dist* d = nullptr;
    detail::Check(ngb_dist_new(options.get(), &d));
    h_.reset(d);
  }
  explicit Dist(ngb_dist* owned) : h_(owned) {}
  static std::string names() { return ngb_distribution_names(); }

  std::int64_t n_params() const { return ngb_dist_n_params(h_.get()); }
  std::int64_t target_dim() const { return ngb_dist_target_dim(h_.get()); }
  std::int64_t n_classes() const { return ngb_dist_n_classes(h_.get()); }
  // The parameters that describe the targets y without features.
  std::vector<double> fit(const std::vector<double>& y) const {
    std::vector<double> out(static_cast<std::size_t>(n_params()));
    detail::Check(ngb_dist_fit(h_.get(), y.data(), static_cast<std::int64_t>(y.size()) / target_dim(), out.data()));
    return out;
  }
  std::vector<double> score(const std::vector<double>& params, const std::vector<double>& y) const {
    std::vector<double> out(rows(params));
    detail::Size(y.size(), out.size() * static_cast<std::size_t>(target_dim()), "y");
    detail::Check(ngb_dist_score(h_.get(), params.data(), y.data(), nullptr, static_cast<std::int64_t>(out.size()), out.data()));
    return out;
  }
  std::vector<double> mean(const std::vector<double>& params) const {
    const std::size_t n = rows(params);
    std::vector<double> out(n * static_cast<std::size_t>(target_dim()));
    detail::Check(ngb_dist_mean(h_.get(), params.data(), static_cast<std::int64_t>(n), out.data()));
    return out;
  }
  std::vector<double> cdf(const std::vector<double>& params, const std::vector<double>& y) const {
    std::vector<double> out(rows(params));
    detail::Size(y.size(), out.size(), "y");
    detail::Check(ngb_dist_cdf(h_.get(), params.data(), y.data(), static_cast<std::int64_t>(out.size()), out.data()));
    return out;
  }
  std::vector<double> quantile(const std::vector<double>& params, double q) const {
    std::vector<double> out(rows(params)), level(out.size(), q);
    detail::Check(ngb_dist_quantile(h_.get(), params.data(), level.data(), static_cast<std::int64_t>(out.size()), out.data()));
    return out;
  }
  std::vector<double> sample(const std::vector<double>& params, Rng* rng) const {
    const std::size_t n = rows(params);
    std::vector<double> out(n * static_cast<std::size_t>(target_dim()));
    detail::Check(ngb_dist_sample(h_.get(), params.data(), static_cast<std::int64_t>(n), rng->get(), out.data()));
    return out;
  }

 private:
  std::size_t rows(const std::vector<double>& params) const {
    const std::size_t k = static_cast<std::size_t>(n_params());
    if (params.empty() || params.size() % k != 0) throw Error(NGB_INVALID, "params is not a whole number of rows");
    return params.size() / k;
  }
  detail::Handle<ngb_dist, ngb_dist_free> h_;
};

// ---- models -----------------------------------------------------------------------------

// What a fit may be given besides options and data.
struct Extras {
  const Dataset* validation = nullptr;
  std::shared_ptr<Distribution> distribution;
  std::shared_ptr<Learner> learner;
  // (iteration, train loss, validation loss or NaN); return false to stop there
  std::function<bool(std::int64_t, double, double)> on_iteration;
  std::function<void(const char*)> log;
};

class Model {
 public:
  static Model train(const Options& options, const Dataset& data, const Extras& extras = Extras()) {
    Model m(extras.distribution, extras.learner);
    m.Run(extras, [&](const ngb_callbacks* cb) {
      ngb_model* out = nullptr;
      const int code = ngb_train(options.get(), data.get(), extras.validation ? extras.validation->get() : nullptr,
                                 m.dist_table(), m.learner_table(), cb, &out);
      m.h_.reset(out);
      return code;
    });
    return m;
  }
  // n_estimators more iterations.
  void train_more(std::int64_t n_estimators, const Dataset& data, const Extras& extras = Extras()) {
    Run(extras, [&](const ngb_callbacks* cb) {
      return ngb_model_continue(h_.get(), n_estimators, data.get(),
                                extras.validation ? extras.validation->get() : nullptr, cb);
    });
  }
  // The distribution and the learner are needed when the model was trained with them.
  static Model load(const std::string& path, std::shared_ptr<Distribution> distribution = nullptr,
                    std::shared_ptr<Learner> learner = nullptr) {
    Model m(std::move(distribution), std::move(learner));
    ngb_model* out = nullptr;
    m.Rethrow(ngb_model_load(path.c_str(), m.dist_table(), m.learner_table(), &out));
    m.h_.reset(out);
    return m;
  }
  void save(const std::string& path) const { Rethrow(ngb_model_save(h_.get(), path.c_str())); }

  std::int64_t n_params() const { return ngb_model_n_params(h_.get()); }
  std::int64_t n_features() const { return ngb_model_n_features(h_.get()); }
  std::int64_t n_iterations() const { return ngb_model_n_iterations(h_.get()); }
  std::int64_t best_iteration() const { return ngb_model_best_iteration(h_.get()); }
  std::int64_t target_dim() const { return ngb_model_target_dim(h_.get()); }
  std::int64_t n_classes() const { return ngb_model_n_classes(h_.get()); }  // 0: regression
  bool on_device() const { return ngb_model_on_device(h_.get()) != 0; }
  std::vector<double> train_loss() const { return Loss(ngb_model_train_loss); }
  std::vector<double> val_loss() const { return Loss(ngb_model_val_loss); }
  // The parameters before the first iteration (n_params values).
  std::vector<double> init_params() const {
    std::vector<double> out(static_cast<std::size_t>(n_params()));
    Rethrow(ngb_model_init_params(h_.get(), out.data()));
    return out;
  }

  // rows x n_params. max_iter: the number of boosting iterations to use; 0 gives the
  // starting distribution, a negative number all of them.
  std::vector<double> predict_params(const Dataset& x, std::int64_t max_iter = -1) const {
    std::vector<double> out(static_cast<std::size_t>(x.rows() * n_params()));
    Rethrow(ngb_model_predict_params(h_.get(), x.get(), max_iter, out.data()));
    return out;
  }
  // The mean (rows x target_dim), or the most likely class.
  std::vector<double> predict(const Dataset& x, std::int64_t max_iter = -1) const {
    std::vector<double> out(static_cast<std::size_t>(x.rows() * target_dim()));
    Rethrow(ngb_model_predict(h_.get(), x.get(), max_iter, out.data()));
    return out;
  }
  // rows x n_classes().
  std::vector<double> predict_proba(const Dataset& x, std::int64_t max_iter = -1) const {
    std::vector<double> out(static_cast<std::size_t>(x.rows() * n_classes()));
    Rethrow(ngb_model_predict_proba(h_.get(), x.get(), max_iter, out.data()));
    return out;
  }
  // Mean score; lower is better.
  double score(const Dataset& data, std::int64_t max_iter = -1) const {
    double out = 0;
    Rethrow(ngb_model_score(h_.get(), data.get(), max_iter, &out));
    return out;
  }
  // n_params x n_features.
  std::vector<double> feature_importances() const {
    std::vector<double> out(static_cast<std::size_t>(n_params() * n_features()));
    Rethrow(ngb_model_feature_importances(h_.get(), out.data()));
    return out;
  }
  Dist distribution() const {
    ngb_dist* d = nullptr;
    detail::Check(ngb_model_dist(h_.get(), &d));
    return Dist(d);
  }
  const ngb_model* get() const { return h_.get(); }

 private:
  Model(std::shared_ptr<Distribution> d, std::shared_ptr<Learner> l)
      : dist_(std::make_unique<detail::Shared<Distribution>>()), learner_(std::make_unique<detail::Shared<Learner>>()) {
    dist_->object = std::move(d);
    learner_->object = std::move(l);
    dist_c_ = detail::Table(dist_.get());
    learner_c_ = detail::Table(learner_.get());
  }
  const ngb_distribution* dist_table() const { return dist_->object ? &dist_c_ : nullptr; }
  const ngb_learner* learner_table() const { return learner_->object ? &learner_c_ : nullptr; }

  // Throws the exception the user's code raised, or an Error.
  void Rethrow(int code) const {
    if (code == NGB_OK) return;
    for (std::exception_ptr* e : {&dist_->error, &learner_->error})
      if (*e) std::rethrow_exception(std::exchange(*e, nullptr));
    detail::Check(code);
  }

  struct Watch {
    const Extras* extras;
    std::exception_ptr error;
  };
  template <class F>
  void Run(const Extras& extras, F&& f) {
    Watch watch{&extras, nullptr};
    ngb_callbacks cb{};
    cb.user = &watch;
    if (extras.on_iteration)
      cb.on_iteration = [](void* u, std::int64_t i, double a, double b) {
        auto* w = static_cast<Watch*>(u);
        try {
          return w->extras->on_iteration(i, a, b) ? 0 : 1;
        } catch (...) {
          w->error = std::current_exception();
          return -1;
        }
      };
    if (extras.log)
      cb.log = [](void* u, const char* line) {
        try {
          static_cast<Watch*>(u)->extras->log(line);
        } catch (...) {
        }
      };
    const int code = f(&cb);
    if (code != NGB_OK && watch.error) std::rethrow_exception(watch.error);
    Rethrow(code);
  }
  std::vector<double> Loss(std::int64_t (*f)(const ngb_model*, double*, std::int64_t)) const {
    std::vector<double> out(static_cast<std::size_t>(f(h_.get(), nullptr, 0)));
    f(h_.get(), out.data(), static_cast<std::int64_t>(out.size()));
    return out;
  }

  // first in the class: the model's custom learners refer to these when it is freed
  std::unique_ptr<detail::Shared<Distribution>> dist_;
  std::unique_ptr<detail::Shared<Learner>> learner_;
  ngb_distribution dist_c_{};
  ngb_learner learner_c_{};
  detail::Handle<ngb_model, ngb_model_free> h_;
};

// The meeting point of the workers of one distributed fit (ngboost.h says how
// the workers are started). It ends its session when it goes out of scope.
class Tracker {
 public:
  // port 0: any free one; the workers have timeout_seconds to show up (0: ten minutes)
  explicit Tracker(std::int64_t n_workers, int port = 0, int timeout_seconds = 0) {
    ngb_tracker* t = nullptr;
    detail::Check(ngb_tracker_start(n_workers, port, timeout_seconds, &t));
    h_.reset(t);
  }
  int port() const { return ngb_tracker_port(h_.get()); }
  // Waits for the workers to finish; throws if one of them failed.
  void wait() { detail::Check(ngb_tracker_wait(h_.get())); }

 private:
  detail::Handle<ngb_tracker, ngb_tracker_free> h_;
};

inline std::string version() { return ngb_version(); }
inline bool device_available(const std::string& device) { return ngb_device_available(device.c_str()) != 0; }

}  // namespace ngboost
