#include "api/estimator.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <locale>
#include <sstream>

#include "api/internal.h"
#include "boost/native_manifold.h"
#include "boost/train.h"
#include "boost/tree_learner.h"
#include "core/device.h"
#include "core/parallel.h"
#include "dist/start.h"
#include "numerics/reduce.h"

namespace ngb {
namespace api {

namespace {

[[noreturn]] void Invalid(const std::string& what) { throw Error(NGB_INVALID, what); }

void CheckCallback(int code, const char* what) {
  if (code != 0) throw Error(NGB_CALLBACK, std::string("the callback '") + what + "' reported an error");
}

// ---- options -----------------------------------------------------------------

bool ParseDouble(const std::string& s, double* out) {
  std::istringstream in(s);
  in.imbue(std::locale::classic());
  return (in >> *out) && (in >> std::ws).eof();
}
bool ParseInt(const std::string& s, std::int64_t* out) {
  std::istringstream in(s);
  in.imbue(std::locale::classic());
  return (in >> *out) && (in >> std::ws).eof();
}
bool IsNone(const std::string& s) { return s == "none" || s == "None" || s.empty(); }

enum class Type { kText, kInt, kReal, kBool, kSize, kReals, kInts };
struct OptionInfo {
  const char* name;
  Type type;
  const char* fallback;
  double lo, hi;  // for numbers
};
const double kNoLimit = 1e300;
const OptionInfo kOptions[] = {
    {"distribution", Type::kText, "Normal", 0, 0},
    {"score", Type::kText, "LogScore", 0, 0},
    {"size", Type::kInt, "0", 0, 1e9},
    {"fixed_df", Type::kReal, "3", 0, kNoLimit},
    {"max_df", Type::kReal, "1000", 0, kNoLimit},
    {"init_df", Type::kReal, "3", 0, kNoLimit},
    {"n_estimators", Type::kInt, "500", 0, 1e9},
    {"learning_rate", Type::kReal, "0.01", -kNoLimit, kNoLimit},
    {"minibatch_frac", Type::kReal, "1", 0, 1},
    {"col_sample", Type::kReal, "1", 0, 1},
    {"tol", Type::kReal, "0.0001", -kNoLimit, kNoLimit},
    {"natural_gradient", Type::kBool, "true", 0, 0},
    {"random_state", Type::kInt, "0", 0, 4294967295.0},
    {"sampling_seed", Type::kInt, "0", 0, 4294967295.0},
    {"early_stopping_rounds", Type::kInt, "none", 1, 1e9},
    {"validation_fraction", Type::kReal, "0.1", 0, 1},
    {"n_threads", Type::kInt, "0", 0, 4096},
    {"tree_method", Type::kText, "auto", 0, 0},
    {"device", Type::kText, "cpu", 0, 0},
    {"max_bin", Type::kInt, "256", 2, 256},
    {"verbose", Type::kBool, "false", 0, 0},
    {"verbose_eval", Type::kInt, "100", 1, 1e9},
    {"init_params", Type::kReals, "none", 0, 0},
    {"max_depth", Type::kInt, "3", 1, 2147483647.0},
    {"criterion", Type::kText, "squared_error", 0, 0},
    {"splitter", Type::kText, "best", 0, 0},
    {"max_features", Type::kSize, "none", 0, 0},
    {"max_leaf_nodes", Type::kInt, "none", 2, 1e12},
    {"min_samples_split", Type::kSize, "2", 0, 0},
    {"min_samples_leaf", Type::kSize, "1", 0, 0},
    {"min_weight_fraction_leaf", Type::kReal, "0", 0, 0.5},
    {"min_impurity_decrease", Type::kReal, "0", 0, kNoLimit},
    {"ccp_alpha", Type::kReal, "0", 0, kNoLimit},
    {"monotonic_cst", Type::kInts, "none", 0, 0},
    {"tree_random_state", Type::kInt, "none", 0, 4294967295.0},
};

const OptionInfo& FindOption(const std::string& key) {
  for (const OptionInfo& o : kOptions)
    if (key == o.name) return o;
  std::string all;
  for (const OptionInfo& o : kOptions) all += std::string(all.empty() ? "" : ", ") + o.name;
  Invalid("unknown option '" + key + "'; known: " + all);
}

std::vector<double> ParseList(const std::string& key, const std::string& s) {
  std::vector<double> out;
  if (IsNone(s)) return out;
  std::istringstream in(s);
  std::string part;
  while (std::getline(in, part, ',')) {
    double v;
    if (!ParseDouble(part, &v)) Invalid("option '" + key + "': '" + s + "' is not a list of numbers");
    out.push_back(v);
  }
  return out;
}

class Reader {
 public:
  explicit Reader(const Options& o) : o_(o) {}
  std::string Text(const char* key) const {
    auto it = o_.values.find(key);
    return it == o_.values.end() ? FindOption(key).fallback : it->second;
  }
  bool None(const char* key) const { return IsNone(Text(key)); }
  std::int64_t Int(const char* key) const {
    std::int64_t v = 0;
    ParseInt(Text(key), &v);
    return v;
  }
  double Real(const char* key) const {
    double v = 0;
    ParseDouble(Text(key), &v);
    return v;
  }
  bool Bool(const char* key) const { return Text(key) == "true" || Text(key) == "1"; }
  bool IsFraction(const char* key) const { return Text(key).find_first_of(".eE") != std::string::npos; }

 private:
  const Options& o_;
};

DistSpec ReadDist(const Options& options) {
  const Reader r(options);
  DistSpec d;
  d.name = r.Text("distribution");
  d.score = r.Text("score");
  d.size = r.Int("size");
  d.fixed_df = r.Real("fixed_df");
  d.max_df = r.Real("max_df");
  d.init_df = r.Real("init_df");
  return d;
}

ExactTreeSpec ReadTree(const Options& options) {
  const Reader r(options);
  ExactTreeSpec s;
  s.has_max_depth = !r.None("max_depth");
  if (s.has_max_depth) s.max_depth = r.Int("max_depth");
  s.min_samples_split_is_fraction = r.IsFraction("min_samples_split");
  if (s.min_samples_split_is_fraction) {
    s.min_samples_split_fraction = r.Real("min_samples_split");
  } else {
    s.min_samples_split = r.Int("min_samples_split");
  }
  s.min_samples_leaf_is_fraction = r.IsFraction("min_samples_leaf");
  if (s.min_samples_leaf_is_fraction) {
    s.min_samples_leaf_fraction = r.Real("min_samples_leaf");
  } else {
    s.min_samples_leaf = r.Int("min_samples_leaf");
  }
  s.min_weight_fraction_leaf = r.Real("min_weight_fraction_leaf");
  s.min_impurity_decrease = r.Real("min_impurity_decrease");
  s.has_random_state = !r.None("tree_random_state");
  if (s.has_random_state) s.random_state = static_cast<std::uint32_t>(r.Int("tree_random_state"));
  const std::string criterion = r.Text("criterion"), splitter = r.Text("splitter"), mf = r.Text("max_features");
  if (criterion == "absolute_error") {
    s.criterion = TreeCriterion::kAbsoluteError;
  } else if (criterion == "poisson") {
    s.criterion = TreeCriterion::kPoisson;
  } else if (criterion != "squared_error") {
    Invalid("option 'criterion' must be squared_error, absolute_error or poisson");
  }
  if (splitter != "best" && splitter != "random") Invalid("option 'splitter' must be best or random");
  s.random_splitter = splitter == "random";
  if (mf == "sqrt") {
    s.max_features = ExactTreeSpec::kSqrt;
  } else if (mf == "log2") {
    s.max_features = ExactTreeSpec::kLog2;
  } else if (!IsNone(mf)) {
    s.max_features = r.IsFraction("max_features") ? ExactTreeSpec::kFraction : ExactTreeSpec::kCount;
    s.max_features_value = r.Real("max_features");
  }
  if (!r.None("max_leaf_nodes")) s.max_leaf_nodes = r.Int("max_leaf_nodes");
  s.ccp_alpha = r.Real("ccp_alpha");
  for (double v : ParseList("monotonic_cst", r.Text("monotonic_cst"))) {
    if (v != 0 && v != 1 && v != -1) Invalid("option 'monotonic_cst' takes 1, 0 and -1");
    s.monotonic.push_back(static_cast<std::int8_t>(v));
  }
  return s;
}

}  // namespace

void Options::Set(const std::string& key, const std::string& value) {
  const OptionInfo& o = FindOption(key);
  const std::string shown = "option '" + key + "': '" + value + "' ";
  auto in_range = [&](double v) {
    if (!(v >= o.lo && v <= o.hi)) Invalid(shown + "is out of range");
  };
  std::int64_t i;
  double v;
  switch (o.type) {
    case Type::kText: break;
    case Type::kInt:
      if (IsNone(value)) {
        if (!IsNone(o.fallback) && key != "max_depth") Invalid(shown + "is not an integer");
        break;
      }
      if (!ParseInt(value, &i)) Invalid(shown + "is not an integer");
      in_range(static_cast<double>(i));
      break;
    case Type::kReal:
      if (!ParseDouble(value, &v)) Invalid(shown + "is not a number");
      in_range(v);
      break;
    case Type::kBool:
      if (value != "true" && value != "false" && value != "1" && value != "0") Invalid(shown + "is not true or false");
      break;
    case Type::kSize:
      if (key == "max_features" && (IsNone(value) || value == "sqrt" || value == "log2")) break;
      if (value.find_first_of(".eE") != std::string::npos) {
        if (!ParseDouble(value, &v) || !(v > 0 && v <= 1) || (key == "min_samples_leaf" && v == 1))
          Invalid(shown + "is not a fraction");
      } else if (!ParseInt(value, &i) || i < (key == "min_samples_split" ? 2 : 1)) {
        Invalid(shown + "is not a valid count");
      }
      break;
    case Type::kReals:
    case Type::kInts: ParseList(key, value);
  }
  values[key] = value;
}

int DefaultThreads(const Options& options) {
  const std::int64_t n = Reader(options).Int("n_threads");
  return n == 0 ? HardwareThreads() : static_cast<int>(n);
}

DistSpec DistFromOptions(const Options& options) { return ReadDist(options); }

// ---- data --------------------------------------------------------------------------

std::unique_ptr<Dataset> Dataset::Dense(const double* x, const float* x32, intp n, intp p) {
  if (n < 1 || p < 1) Invalid("the features need at least one row and one column");
  auto d = std::make_unique<Dataset>();
  d->n = n;
  d->p = p;
  std::vector<float> cast;
  if (x != nullptr) {
    cast.resize(static_cast<size_t>(n * p));
    for (size_t i = 0; i < cast.size(); i++) cast[i] = static_cast<float>(x[i]);
    x32 = cast.data();
  }
  for (intp i = 0; i < n * p; i++)
    if (std::isinf(x32[i])) Invalid("the features contain an infinite value, or one too large for float32");
  d->features = FeatureMatrix::FromRowMajor(x32, n, p, 1);
  return d;
}

std::unique_ptr<Dataset> Dataset::Csr(const std::int64_t* indptr, const std::int64_t* indices, const double* data,
                                      intp n, intp p) {
  if (n < 1 || p < 1) Invalid("the features need at least one row and one column");
  if (n > std::numeric_limits<std::int32_t>::max()) Invalid("too many rows for a sparse matrix");
  if (indptr[0] != 0) Invalid("indptr has to start at 0");
  for (intp i = 0; i < n; i++)
    if (indptr[i + 1] < indptr[i]) Invalid("indptr has to be non-decreasing");
  const std::int64_t nnz = indptr[n];
  if (nnz > std::numeric_limits<std::int32_t>::max()) Invalid("too many entries for a sparse matrix");
  auto d = std::make_unique<Dataset>();
  d->n = n;
  d->p = p;
  d->is_sparse = true;
  SparseMatrix& s = d->sparse;
  s.n = n;
  s.p = p;
  s.indptr.assign(static_cast<size_t>(p) + 1, 0);
  for (std::int64_t q = 0; q < nnz; q++) {
    if (indices[q] < 0 || indices[q] >= p) Invalid("a column index of the sparse matrix is out of range");
    if (!std::isfinite(static_cast<float>(data[q])))
      Invalid("a sparse matrix cannot hold missing or infinite values");
    s.indptr[static_cast<size_t>(indices[q]) + 1]++;
  }
  for (size_t j = 0; j < static_cast<size_t>(p); j++) s.indptr[j + 1] += s.indptr[j];
  s.indices.resize(static_cast<size_t>(nnz));
  s.data.resize(static_cast<size_t>(nnz));
  std::vector<std::int32_t> next(s.indptr.begin(), s.indptr.end() - 1);
  for (intp i = 0; i < n; i++)
    for (std::int64_t q = indptr[i]; q < indptr[i + 1]; q++) {
      const size_t j = static_cast<size_t>(indices[q]);
      const std::int32_t at = next[j]++;
      if (at > s.indptr[j] && s.indices[static_cast<size_t>(at) - 1] == i)
        Invalid("the sparse matrix has two entries for one position");
      s.indices[static_cast<size_t>(at)] = static_cast<std::int32_t>(i);
      s.data[static_cast<size_t>(at)] = static_cast<float>(data[q]);
    }
  return d;
}

FeatureMatrix Dataset::Densify(int n_threads) const {
  std::vector<float> x(static_cast<size_t>(n * p), 0.0f);
  for (intp j = 0; j < p; j++)
    for (std::int32_t q = sparse.indptr[static_cast<size_t>(j)]; q < sparse.indptr[static_cast<size_t>(j) + 1]; q++)
      x[static_cast<size_t>(sparse.indices[static_cast<size_t>(q)] * p + j)] = sparse.data[static_cast<size_t>(q)];
  return FeatureMatrix::FromRowMajor(x.data(), n, p, n_threads);
}

std::unique_ptr<Dataset> Dataset::Rows(const std::vector<std::int64_t>& rows) const {
  auto d = std::make_unique<Dataset>();
  d->n = static_cast<intp>(rows.size());
  d->p = p;
  d->y_dim = y_dim;
  d->is_sparse = is_sparse;
  if (is_sparse) {
    std::vector<intp> cols(static_cast<size_t>(p));
    for (intp j = 0; j < p; j++) cols[static_cast<size_t>(j)] = j;
    d->sparse = sparse.Select(rows.data(), d->n, cols.data(), p);
  } else {
    std::vector<float> x(rows.size() * static_cast<size_t>(p));
    for (size_t i = 0; i < rows.size(); i++)
      for (size_t j = 0; j < static_cast<size_t>(p); j++) x[i * static_cast<size_t>(p) + j] = features.cols[j][rows[i]];
    d->features = FeatureMatrix::FromRowMajor(x.data(), d->n, p, 1);
  }
  for (std::int64_t r : rows) {
    for (intp j = 0; j < y_dim; j++) d->y.push_back(y[static_cast<size_t>(r * y_dim + j)]);
    if (!event.empty()) d->event.push_back(event[static_cast<size_t>(r)]);
    if (!weight.empty()) d->weight.push_back(weight[static_cast<size_t>(r)]);
  }
  return d;
}

namespace {

DataRef RefOf(const Dataset& d, int token) {
  DataRef r;
  r.token = token;
  r.n = d.n;
  r.p = d.p;
  r.features = d.is_sparse ? nullptr : &d.features;
  r.sparse = d.is_sparse ? &d.sparse : nullptr;
  return r;
}

// ---- the user's distribution ------------------------------------------------------

class UserKernel final : public DistKernel {
 public:
  UserKernel(const ngb_distribution& d, intp y_dim) : d_(d), y_dim_(y_dim) {}
  intp n_params() const override { return d_.n_params; }
  bool serial() const override { return true; }
  bool monte_carlo() const override { return d_.metric == nullptr; }
  intp sample_dim() const override { return y_dim_; }
  void Score(const double* p, const Targets& t, intp n, double* out) const override {
    const ngb_targets targets{t.y, t.y_dim, t.event};
    CheckCallback(d_.score(d_.user, p, &targets, n, out), "score");
  }
  void DScore(const double* p, const Targets& t, intp n, double* out) const override {
    const ngb_targets targets{t.y, t.y_dim, t.event};
    CheckCallback(d_.d_score(d_.user, p, &targets, n, out), "d_score");
  }
  void Metric(const double* p, intp n, double* out) const override {
    CheckCallback(d_.metric(d_.user, p, n, out), "metric");
  }
  bool Sample(const double* p, intp n, LegacyRandom* rng, double* out) const override {
    ngb_rng handle(rng);
    CheckCallback(d_.sample(d_.user, p, n, &handle, out), "sample");
    return true;
  }

 private:
  ngb_distribution d_;
  intp y_dim_;
};

// Targets in the form the kernels take.
struct KernelTargets {
  std::vector<std::int64_t> label;
  std::vector<std::uint8_t> event;
  TargetStore store;
};

}  // namespace

std::unique_ptr<DistKernel> CustomKernel(const ngb_distribution& d, intp y_dim) {
  return std::make_unique<UserKernel>(d, y_dim);
}

// ---- the user's base learner --------------------------------------------------------

struct Learner {
  ngb_learner ops;
};

namespace {

class UserFitted final : public FittedLearner {
 public:
  UserFitted(std::shared_ptr<Learner> learner, void* object) : learner_(std::move(learner)), object_(object) {}
  ~UserFitted() override {
    if (learner_->ops.free_fitted != nullptr) learner_->ops.free_fitted(learner_->ops.user, object_);
  }
  void PredictBatch(const FitBatch& batch, double* out) const override {
    if (batch.sparse != nullptr) {
      std::vector<intp> all(static_cast<size_t>(batch.sparse->p));
      for (size_t j = 0; j < all.size(); j++) all[j] = static_cast<intp>(j);
      Run(*batch.sparse, all.data(), batch.n_cols, out);
    } else {
      Run(batch.cols, batch.rows.n, batch.n_cols, out);
    }
  }
  void PredictAll(const DataRef& data, const intp* col_idx, intp n_cols, int, double* out) const override {
    if (data.sparse != nullptr) return Run(*data.sparse, col_idx, n_cols, out);
    std::vector<const float*> cols(static_cast<size_t>(n_cols));
    for (intp j = 0; j < n_cols; j++) cols[static_cast<size_t>(j)] = data.features->cols[static_cast<size_t>(col_idx[j])];
    Run(cols.data(), data.n, n_cols, out);
  }
  const void* object() const { return object_; }

  // The columns of a sparse matrix, dense.
  static std::vector<std::vector<float>> Dense(const SparseMatrix& x, const intp* cols, intp n_cols) {
    std::vector<std::vector<float>> out;
    for (intp j = 0; j < n_cols; j++) {
      out.emplace_back(static_cast<size_t>(x.n), 0.0f);
      const size_t c = static_cast<size_t>(cols[j]);
      for (std::int32_t q = x.indptr[c]; q < x.indptr[c + 1]; q++)
        out.back()[static_cast<size_t>(x.indices[static_cast<size_t>(q)])] = x.data[static_cast<size_t>(q)];
    }
    return out;
  }

 private:
  void Run(const float* const* cols, intp n, intp n_cols, double* out) const {
    CheckCallback(learner_->ops.predict(learner_->ops.user, object_, cols, n, n_cols, out), "predict");
  }
  void Run(const SparseMatrix& x, const intp* col_idx, intp n_cols, double* out) const {
    const auto dense = Dense(x, col_idx, n_cols);
    std::vector<const float*> cols;
    for (const auto& c : dense) cols.push_back(c.data());
    Run(cols.data(), x.n, n_cols, out);
  }
  std::shared_ptr<Learner> learner_;
  void* object_;
};

class UserLearner final : public BaseLearner {
 public:
  UserLearner(std::shared_ptr<Learner> learner, intp k) : learner_(std::move(learner)), k_(k) {}
  bool NeedsSeed() const override { return true; }
  bool WantsNativeBatch() const override { return true; }
  bool Concurrent() const override { return false; }
  std::unique_ptr<FittedLearner> Fit(const FitBatch& batch, const double* g, const double* w,
                                     std::int64_t seed) override {
    const float* const* cols = batch.cols;
    std::vector<std::vector<float>> dense;
    std::vector<const float*> pointers;
    if (batch.sparse != nullptr) {
      std::vector<intp> all(static_cast<size_t>(batch.n_cols));
      for (size_t j = 0; j < all.size(); j++) all[j] = static_cast<intp>(j);
      dense = UserFitted::Dense(*batch.sparse, all.data(), batch.n_cols);
      for (const auto& c : dense) pointers.push_back(c.data());
      cols = pointers.data();
    }
    void* object = nullptr;
    CheckCallback(learner_->ops.fit(learner_->ops.user, k_, cols, batch.rows.n, batch.n_cols, g, w,
                                    static_cast<std::uint32_t>(seed), &object),
                  "fit");
    return std::make_unique<UserFitted>(learner_, object);
  }

 private:
  std::shared_ptr<Learner> learner_;
  intp k_;
};

// The kernel of an estimator, ready to score `targets`.
std::unique_ptr<NativeManifold> MakeManifold(const Estimator& e, bool exact, int n_threads, KernelSpec* spec) {
  std::unique_ptr<DistKernel> kernel;
  if (e.custom_dist) {
    kernel = CustomKernel(e.custom, e.y_dim);
  } else {
    *spec = ToKernelSpec(e.dist, exact);
    kernel = MakeKernel(*spec);
    if (!kernel) Invalid("no kernel for the distribution " + e.dist.name);
  }
  return std::make_unique<NativeManifold>(std::move(kernel), n_threads, exact);
}

KernelTargets TargetsFor(const Estimator& e, const Dataset& d) {
  KernelTargets t;
  if (d.y_dim == 0) Invalid("the dataset has no targets");
  if (d.y_dim != e.y_dim) Invalid("the targets have another number of columns than the model's");
  t.store.y = d.y.data();
  t.store.y_dim = d.y_dim;
  if (e.custom_dist) {
    if (!d.event.empty()) t.store.event = d.event.data();
    return t;
  }
  if (!d.event.empty() && !Censored(e.dist))
    Invalid(e.dist.name + " does not take censored targets; LogNormal and Exponential do");
  if (KindOf(e.dist) == TargetKind::kLabel) {
    const intp classes = Classes(e.dist);
    for (double v : d.y) {
      if (!(v >= 0 && v < static_cast<double>(classes)) || v != std::floor(v))
        Invalid("class labels have to be 0 to " + std::to_string(classes - 1));
      t.label.push_back(static_cast<std::int64_t>(v));
    }
    t.store.label = t.label.data();
    t.store.y = nullptr;
  } else if (Censored(e.dist)) {
    t.event = d.event;
    if (t.event.empty()) t.event.assign(static_cast<size_t>(d.n), 1);
    t.store.event = t.event.data();
  }
  return t;
}

Targets ViewOf(const TargetStore& s) {
  Targets t;
  t.y = s.y;
  t.label = s.label;
  t.event = s.event;
  t.y_dim = s.y_dim;
  return t;
}

struct Stopped {};  // the user asked to stop and keep the model

}  // namespace

std::unique_ptr<Estimator> NewEstimator(const Options& options, const ngb_distribution* dist,
                                        const ngb_learner* learner) {
  auto e = std::make_unique<Estimator>();
  const Reader r(options);
  e->options = options;
  e->learning_rate = r.Real("learning_rate");
  e->rng.Seed(static_cast<std::uint32_t>(r.Int("random_state")));
  e->sampler.bits.Seed(static_cast<std::uint32_t>(r.Int("sampling_seed")));
  if (dist != nullptr) {
    if (dist->n_params < 1 || dist->fit == nullptr || dist->score == nullptr || dist->d_score == nullptr)
      Invalid("a custom distribution needs n_params, fit, score and d_score");
    e->custom_dist = true;
    e->custom = *dist;
  } else {
    e->dist = ReadDist(options);
  }
  if (learner != nullptr) {
    if (learner->fit == nullptr || learner->predict == nullptr) Invalid("a custom learner needs fit and predict");
    e->learner = std::make_shared<Learner>(Learner{*learner});
  }
  return e;
}

void Estimator::Fit(const Dataset& train_in, const Dataset* val, const ngb_callbacks* callbacks) {
  const Reader r(options);
  const Dataset* train = &train_in;
  const int threads = DefaultThreads(options);
  if (train->y_dim == 0) Invalid("the training data has no targets");
  if (n_features != 0 && train->p != n_features) Invalid("the training data has another number of features than the model");
  if (val != nullptr && (val->p != train->p || val->y_dim != train->y_dim))
    Invalid("the validation data does not have the shape of the training data");
  if (val != nullptr && train->weight.empty() != val->weight.empty())
    Invalid("give weights for both the training and the validation data, or for neither");

  // An automatic validation set: sklearn's train_test_split.
  std::unique_ptr<Dataset> own_train, own_val;
  if (!r.None("early_stopping_rounds") && val == nullptr) {
    const intp n_val = static_cast<intp>(std::ceil(r.Real("validation_fraction") * static_cast<double>(train->n)));
    if (n_val < 1 || n_val >= train->n) Invalid("validation_fraction leaves no rows to train or to validate on");
    std::vector<std::int64_t> order = rng.ChoiceNoReplace(train->n, train->n);
    own_val = train->Rows({order.begin(), order.begin() + n_val});
    own_train = train->Rows({order.begin() + n_val, order.end()});
    train = own_train.get();
    val = own_val.get();
  }

  y_dim = train->y_dim;
  if (native() && dist.size == 0) {
    if (dist.name == "Categorical") {
      dist.size = static_cast<intp>(*std::max_element(train_in.y.begin(), train_in.y.end())) + 1;
      if (dist.size > 1000000) Invalid("the targets are not class numbers");
      dist.size = std::max<intp>(dist.size, 2);
    }
    if (dist.name == "MultivariateNormal") dist.size = y_dim;
  }
  if (native() && y_dim != (KindOf(dist) == TargetKind::kVector ? dist.size : 1))
    Invalid("the targets have the wrong number of columns for " + dist.name);

  // ---- engine ----
  const DeviceSpec device = ParseDevice(r.Text("device"));
  const std::string method = r.Text("tree_method");
  if (method != "auto" && method != "exact" && method != "hist") Invalid("tree_method must be auto, exact or hist");
  const bool on_cpu = device.kind == DeviceKind::kCpu;
  if (!on_cpu && method == "exact") Invalid("tree_method=exact runs on the CPU only");
  const std::string problem = DeviceProblem(device);
  if (!problem.empty()) Invalid(problem);
  const bool hist = learner == nullptr && (method == "hist" || (method == "auto" && !on_cpu));
  if (learner != nullptr && !on_cpu) Invalid("a custom base learner runs on the CPU");
  const ExactTreeSpec tree = ReadTree(options);
  if (hist) {
    if (tree.general()) Invalid("tree_method=hist does not take the options criterion, splitter, max_features, "
                                "max_leaf_nodes, ccp_alpha and monotonic_cst; tree_method=exact does");
    if (!tree.has_max_depth || tree.max_depth > 12) Invalid("tree_method=hist needs a max_depth between 1 and 12");
  }

  // ---- distribution ----
  KernelSpec spec;
  auto manifold = MakeManifold(*this, !hist, threads, &spec);
  const intp k = manifold->n_params();
  KernelTargets train_targets = TargetsFor(*this, *train), val_targets;
  manifold->SetTargets(0, train_targets.store);
  if (val != nullptr) {
    val_targets = TargetsFor(*this, *val);
    manifold->SetTargets(1, val_targets.store);
  }
  const bool natural = r.Bool("natural_gradient");
  if (natural && custom_dist && custom.metric == nullptr && custom.sample == nullptr)
    Invalid("the natural gradient of a custom distribution needs `metric` or `sample`");
  RandomSource source;
  source.load = [this](LegacyRandom* x) { *x = sampler; };
  source.store = [this](const LegacyRandom& x) { sampler = x; };
  manifold->SetRandomSource(std::move(source));

  // ---- starting point ----
  std::vector<double> start = ParseList("init_params", r.Text("init_params"));
  if (start.empty()) {
    const Targets t = ViewOf(train_targets.store);
    if (custom_dist) {
      start.assign(static_cast<size_t>(k), 0.0);
      const ngb_targets targets{t.y, t.y_dim, t.event};
      CheckCallback(custom.fit(custom.user, &targets, train->n, start.data()), "fit");
    } else {
      PoolScope pool(threads);
      start = FitMarginal(spec, t, train->n, threads, dist.init_df).params;
    }
  }
  if (static_cast<intp>(start.size()) != k)
    Invalid("init_params needs " + std::to_string(k) + " values for this distribution");
  for (double v : start)
    if (!std::isfinite(v)) Invalid("the starting parameters are not finite; the targets do not suit the distribution");
  model.init_params = start;
  n_features = train->p;

  // ---- learners ----
  FeatureMatrix dense_train;
  DataRef train_ref = RefOf(*train, 0), val_ref;
  if (val != nullptr) val_ref = RefOf(*val, 1);
  if (hist && train->is_sparse) {
    dense_train = train->Densify(threads);
    train_ref.sparse = nullptr;
    train_ref.features = &dense_train;
  }
  std::shared_ptr<HistContext> context;
  if (hist) context = MakeHistContext(*train_ref.features, static_cast<int>(r.Int("max_bin")), device, threads, nullptr);
  std::vector<std::unique_ptr<BaseLearner>> learners;
  TrainJob job;
  for (intp j = 0; j < k; j++) {
    if (learner != nullptr) {
      learners.push_back(std::make_unique<UserLearner>(learner, j));
    } else if (hist) {
      learners.push_back(std::make_unique<HistTreeLearner>(tree, context));
      job.hist_specs.push_back(tree);
    } else {
      learners.push_back(std::make_unique<ExactTreeLearner>(tree));
    }
    job.learners.push_back(learners.back().get());
  }

  BoosterConfig c;
  c.n_estimators = r.Int("n_estimators");
  c.learning_rate = learning_rate;
  c.minibatch_frac = r.Real("minibatch_frac");
  c.col_sample = r.Real("col_sample");
  c.tol = r.Real("tol");
  c.natural_gradient = natural;
  c.use_early_stopping = !r.None("early_stopping_rounds");
  if (c.use_early_stopping) c.early_stopping_rounds = r.Int("early_stopping_rounds");
  c.n_threads = threads;
  if (static_cast<intp>(c.minibatch_frac * static_cast<double>(train->n)) < 1) Invalid("minibatch_frac leaves no rows");

  // ---- progress ----
  const bool verbose = r.Bool("verbose");
  const intp verbose_eval = r.Int("verbose_eval");
  const bool watched = callbacks != nullptr && callbacks->on_iteration != nullptr;
  auto log = [callbacks](const char* line) {
    if (callbacks != nullptr && callbacks->log != nullptr) {
      callbacks->log(callbacks->user, line);
    } else {
      std::fprintf(stderr, "%s\n", line);
    }
  };
  c.verbose = verbose || watched;
  c.verbose_eval = watched ? 1 : verbose_eval;
  std::vector<double> seen_train, seen_val;
  int answer = 0;
  FitHooks hooks;
  hooks.on_verbose = [&](intp itr, double loss, double val_loss, double scale, double norm) {
    if (verbose && itr % verbose_eval == 0) {
      char line[200];
      std::snprintf(line, sizeof line, "[iter %lld] loss=%.4f val_loss=%.4f scale=%.4f norm=%.4f",
                    static_cast<long long>(itr), loss, val_loss, scale, norm);
      log(line);
    }
    if (watched) {
      seen_train.push_back(loss);
      if (val != nullptr) seen_val.push_back(val_loss);
      answer = callbacks->on_iteration(callbacks->user, itr, loss,
                                       val != nullptr ? val_loss : std::numeric_limits<double>::quiet_NaN());
    }
  };
  hooks.on_message = [&](int kind, intp itr, double value) {
    if (!verbose) return;
    char line[200];
    if (kind == 0) {
      std::snprintf(line, sizeof line, "== Early stopping achieved. Best iteration %lld (val_loss=%.4f)",
                    static_cast<long long>(itr), value);
    } else {
      std::snprintf(line, sizeof line, "== Quitting at iteration %lld: the gradient is below tol",
                    static_cast<long long>(itr));
    }
    log(line);
  };
  hooks.on_iteration_end = [&]() {
    if (answer == 1) throw Stopped();
    if (answer != 0) throw Error(NGB_CALLBACK, "the callback 'on_iteration' reported an error");
  };

  job.model = &model;
  job.config = c;
  job.manifold = manifold.get();
  job.kernel = custom_dist ? nullptr : &spec;
  job.targets = &train_targets.store;
  job.hist = context.get();
  job.train = train_ref;
  job.weight = train->weight.empty() ? nullptr : train->weight.data();
  job.val = val != nullptr ? &val_ref : nullptr;
  job.val_weight = val != nullptr && !val->weight.empty() ? val->weight.data() : nullptr;
  job.rng = &rng;
  TrainReport report;
  has_best = false;
  best_iteration = -1;
  auto keep_seen = [&]() {
    train_loss = seen_train;
    val_loss = seen_val;
    const intp first = static_cast<intp>(model.iterations.size()) - static_cast<intp>(val_loss.size());
    for (size_t i = 0; i < val_loss.size(); i++)
      if (!has_best || val_loss[i] < val_loss[static_cast<size_t>(best_iteration - first)]) {
        has_best = true;
        best_iteration = first + static_cast<intp>(i);
      }
  };
  try {
    const FitOutput out = Train(job, hooks, &report);
    train_loss = out.loss_list;
    val_loss = out.val_loss_list;
    has_best = out.has_best;
    best_iteration = out.has_best ? out.best_val_loss_itr : -1;
    on_device = report.on_device;
    if (out.status == FitOutput::kNonFiniteGradient)
      throw Error(NGB_DIVERGED, "the fit diverged at iteration " + std::to_string(out.status_itr) +
                                    ": the gradient has non-finite values. Try a lower learning_rate, shallower trees "
                                    "or larger leaves, or early stopping with validation data.");
  } catch (const Stopped&) {
    keep_seen();
  } catch (const Error& e) {
    if (e.code == NGB_CALLBACK) keep_seen();
    throw;
  }
}

void Estimator::PredictParams(const Dataset& x, intp max_iter, int n_threads, double* out) const {
  if (x.p != n_features)
    Invalid("the data has " + std::to_string(x.p) + " features, the model " + std::to_string(n_features));
  if (max_iter < 0) Invalid("max_iter cannot be negative");
  PredParam(model, learning_rate, RefOf(x, 0), max_iter, n_threads, out);
}

double Estimator::Score(const Dataset& data, intp max_iter, int n_threads) const {
  KernelSpec spec;
  auto manifold = MakeManifold(*this, true, n_threads, &spec);
  const KernelTargets t = TargetsFor(*this, data);
  manifold->SetTargets(0, t.store);
  std::vector<double> params(static_cast<size_t>(data.n * model.n_params()));
  PredictParams(data, max_iter, n_threads, params.data());
  PoolScope pool(n_threads);
  ngb::RowSet rows;
  rows.n = data.n;
  return manifold->TotalScore(RefOf(data, 0), rows, params.data(), data.weight.empty() ? nullptr : data.weight.data());
}

void Estimator::Mean(const double* params, intp n, double* out) const {
  if (!custom_dist) return api::Mean(dist, params, n, out);
  if (custom.mean == nullptr) Invalid("the custom distribution has no `mean`");
  CheckCallback(custom.mean(custom.user, params, n, out), "mean");
}

bool Estimator::FeatureImportances(double* out) const {
  const intp k = model.n_params();
  std::fill(out, out + k * n_features, 0.0);
  for (const IterationRecord& it : model.iterations)
    for (intp j = 0; j < k; j++) {
      const Tree* tree = it.learners[static_cast<size_t>(j)]->tree();
      if (tree == nullptr) return false;
      // DecisionTreeRegressor.feature_importances_
      std::vector<double> imp(it.col_idx.size(), 0.0);
      double sum = 0.0;
      for (const TreeNode& node : tree->nodes) {
        if (node.left_child == kTreeLeaf) continue;
        const TreeNode &l = tree->nodes[static_cast<size_t>(node.left_child)],
                       &r = tree->nodes[static_cast<size_t>(node.right_child)];
        const double gain = node.weighted_n_node_samples * node.impurity - l.weighted_n_node_samples * l.impurity -
                            r.weighted_n_node_samples * r.impurity;
        imp[static_cast<size_t>(node.feature)] += gain;
        sum += gain;
      }
      if (sum > 0)
        for (size_t f = 0; f < imp.size(); f++) out[j * n_features + it.col_idx[f]] += it.scale * imp[f] / sum;
    }
  for (intp j = 0; j < k; j++) {
    double sum = 0.0;
    for (intp f = 0; f < n_features; f++) sum += out[j * n_features + f];
    if (sum > 0)
      for (intp f = 0; f < n_features; f++) out[j * n_features + f] /= sum;
  }
  return true;
}

// ---- file format ------------------------------------------------------------------------
// "NGBOOST1", then little-endian fields in the order written below. Integers and
// counts are 64 bits, reals are doubles, texts and blobs are a count and bytes.

namespace {

const char kMagic[8] = {'N', 'G', 'B', 'O', 'O', 'S', 'T', '1'};

class Writer {
 public:
  void Raw(const void* p, size_t n) { out_.append(static_cast<const char*>(p), n); }
  void I(std::int64_t v) { Raw(&v, 8); }
  void D(double v) { Raw(&v, 8); }
  void S(const std::string& s) {
    I(static_cast<std::int64_t>(s.size()));
    Raw(s.data(), s.size());
  }
  void Ds(const std::vector<double>& v) {
    I(static_cast<std::int64_t>(v.size()));
    Raw(v.data(), v.size() * 8);
  }
  std::string Take() { return std::move(out_); }

 private:
  std::string out_;
};

class Parser {
 public:
  explicit Parser(const std::string& b) : b_(b) {}
  void Raw(void* p, size_t n) {
    if (n > b_.size() - at_) Bad();
    std::memcpy(p, b_.data() + at_, n);
    at_ += n;
  }
  std::int64_t I() {
    std::int64_t v;
    Raw(&v, 8);
    return v;
  }
  // A count of things that take at least `unit` bytes each.
  size_t Count(size_t unit) {
    const std::int64_t v = I();
    if (v < 0 || static_cast<std::uint64_t>(v) > (b_.size() - at_) / unit) Bad();
    return static_cast<size_t>(v);
  }
  bool Flag() {
    const std::int64_t v = I();
    if (v != 0 && v != 1) Bad();
    return v == 1;
  }
  double D() {
    double v;
    Raw(&v, 8);
    return v;
  }
  std::string S() {
    std::string s(Count(1), '\0');
    Raw(&s[0], s.size());
    return s;
  }
  std::vector<double> Ds() {
    std::vector<double> v(Count(8));
    Raw(v.data(), v.size() * 8);
    return v;
  }
  bool done() const { return at_ == b_.size(); }
  [[noreturn]] static void Bad() { throw Error(NGB_IO, "the data is not a libngboost model, or is damaged"); }

 private:
  const std::string& b_;
  size_t at_ = 0;
};

void WriteTree(Writer* w, const Tree& t) {
  w->I(t.max_depth);
  w->I(t.node_count());
  for (size_t i = 0; i < t.nodes.size(); i++) {
    const TreeNode& n = t.nodes[i];
    w->I(n.left_child);
    w->I(n.right_child);
    w->I(n.feature);
    w->D(n.threshold);
    w->D(n.impurity);
    w->I(n.n_node_samples);
    w->D(n.weighted_n_node_samples);
    w->I(n.missing_go_to_left);
    w->D(t.value[i]);
  }
}

Tree ReadTreeNodes(Parser* p, intp n_cols) {
  Tree t;
  t.n_features = n_cols;
  t.max_depth = p->I();
  const size_t n = p->Count(72);
  if (n == 0) Parser::Bad();
  const intp count = static_cast<intp>(n);
  for (intp i = 0; i < count; i++) {
    TreeNode node;
    std::memset(&node, 0, sizeof node);
    node.left_child = p->I();
    node.right_child = p->I();
    node.feature = p->I();
    node.threshold = p->D();
    node.impurity = p->D();
    node.n_node_samples = p->I();
    node.weighted_n_node_samples = p->D();
    node.missing_go_to_left = p->Flag();
    const bool leaf = node.left_child == kTreeLeaf;
    node.split_kind = leaf ? kSplitLeaf : kSplitNumeric;
    // children come after their parent, so that a walk always ends
    if (leaf ? node.right_child != kTreeLeaf
             : (node.left_child <= i || node.left_child >= count || node.right_child <= i ||
                node.right_child >= count || node.feature < 0 || node.feature >= n_cols))
      Parser::Bad();
    t.nodes.push_back(node);
    t.value.push_back(p->D());
  }
  return t;
}

}  // namespace

std::string Estimator::Save() const {
  Writer w;
  w.Raw(kMagic, sizeof kMagic);
  w.I(custom_dist);
  w.I(learner != nullptr);
  w.S(dist.name);
  w.S(dist.score);
  w.I(dist.size);
  w.D(dist.fixed_df);
  w.D(dist.max_df);
  w.D(dist.init_df);
  w.I(static_cast<std::int64_t>(options.values.size()));
  for (const auto& kv : options.values) {
    w.S(kv.first);
    w.S(kv.second);
  }
  w.D(learning_rate);
  w.I(n_features);
  w.I(y_dim);
  w.I(has_best ? best_iteration : -1);
  w.Ds(train_loss);
  w.Ds(val_loss);
  for (const LegacyRandom* r : {&sampler}) {
    w.Raw(r->bits.key(), sizeof(std::uint32_t) * MT19937::kN);
    w.I(r->bits.pos());
    w.I(r->has_gauss);
    w.D(r->gauss);
  }
  w.Raw(rng.key(), sizeof(std::uint32_t) * MT19937::kN);
  w.I(rng.pos());
  w.Ds(model.init_params);
  w.I(static_cast<std::int64_t>(model.iterations.size()));
  for (const IterationRecord& it : model.iterations) {
    w.D(it.scale);
    w.I(it.scale_is_int);
    w.I(static_cast<std::int64_t>(it.col_idx.size()));
    for (intp c : it.col_idx) w.I(c);
    for (const auto& l : it.learners) {
      if (l->tree() != nullptr) {
        WriteTree(&w, *l->tree());
        continue;
      }
      const auto* fitted = dynamic_cast<const UserFitted*>(l.get());
      if (fitted == nullptr || learner == nullptr || learner->ops.save == nullptr)
        Invalid("the custom learner has no `save`");
      std::string blob;
      CheckCallback(learner->ops.save(
                        learner->ops.user, fitted->object(),
                        [](void* context, const void* bytes, std::int64_t size) {
                          static_cast<std::string*>(context)->append(static_cast<const char*>(bytes),
                                                                     static_cast<size_t>(size));
                        },
                        &blob),
                    "save");
      w.S(blob);
    }
  }
  return w.Take();
}

std::unique_ptr<Estimator> Estimator::Load(const std::string& bytes, const ngb_distribution* custom_distribution,
                                           const ngb_learner* custom_learner) {
  Parser p(bytes);
  char magic[sizeof kMagic];
  p.Raw(magic, sizeof magic);
  if (std::memcmp(magic, kMagic, sizeof kMagic) != 0) Parser::Bad();
  const bool has_dist = p.Flag(), has_learner = p.Flag();
  if (has_dist && custom_distribution == nullptr) Invalid("this model needs its custom distribution to be loaded");
  if (has_learner && (custom_learner == nullptr || custom_learner->load == nullptr))
    Invalid("this model needs its custom learner, with `load`, to be loaded");
  DistSpec d;
  d.name = p.S();
  d.score = p.S();
  d.size = p.I();
  d.fixed_df = p.D();
  d.max_df = p.D();
  d.init_df = p.D();
  Options options;
  for (size_t i = p.Count(16); i > 0; i--) {
    const std::string key = p.S(), value = p.S();
    options.Set(key, value);
  }
  auto e = NewEstimator(options, has_dist ? custom_distribution : nullptr, has_learner ? custom_learner : nullptr);
  if (!has_dist) e->dist = d;
  e->learning_rate = p.D();
  e->n_features = p.I();
  e->y_dim = p.I();
  e->best_iteration = p.I();
  e->has_best = e->best_iteration >= 0;
  e->train_loss = p.Ds();
  e->val_loss = p.Ds();
  std::uint32_t key[MT19937::kN];
  auto position = [&p]() {
    const std::int64_t pos = p.I();
    if (pos < 0 || pos > MT19937::kN) Parser::Bad();
    return static_cast<int>(pos);
  };
  p.Raw(key, sizeof key);
  e->sampler.bits.SetState(key, position());
  e->sampler.has_gauss = p.Flag();
  e->sampler.gauss = p.D();
  p.Raw(key, sizeof key);
  e->rng.SetState(key, position());
  e->model.init_params = p.Ds();
  if (e->n_features < 1 || e->y_dim < 1) Parser::Bad();
  KernelSpec spec;
  if (MakeManifold(*e, false, 1, &spec)->n_params() != e->model.n_params()) Parser::Bad();
  for (size_t left = p.Count(24); left > 0; left--) {
    IterationRecord it;
    it.scale = p.D();
    it.scale_is_int = p.Flag();
    for (size_t c = p.Count(8); c > 0; c--) {
      const intp col = p.I();
      if (col < 0 || col >= e->n_features) Parser::Bad();
      it.col_idx.push_back(col);
    }
    for (intp j = 0; j < e->model.n_params(); j++) {
      it.seeds.push_back(-1);
      if (!has_learner) {
        it.learners.push_back(std::make_unique<FittedTree>(ReadTreeNodes(&p, static_cast<intp>(it.col_idx.size()))));
        continue;
      }
      const std::string blob = p.S();
      void* object = nullptr;
      const ngb_learner& ops = e->learner->ops;
      CheckCallback(ops.load(ops.user, blob.data(), static_cast<std::int64_t>(blob.size()), &object), "load");
      it.learners.push_back(std::make_unique<UserFitted>(e->learner, object));
    }
    e->model.iterations.push_back(std::move(it));
  }
  if (!p.done()) Parser::Bad();
  return e;
}

}  // namespace api
}  // namespace ngb
