// The C++ interface (include/ngboost.hpp), run without Python.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "ngboost.hpp"

namespace {

int checks = 0;
#define CHECK(x)                                                        \
  do {                                                                  \
    checks++;                                                           \
    if (!(x)) {                                                         \
      std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

template <class F>
std::string Message(F&& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}
bool Has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

using Vec = std::vector<double>;
constexpr std::int64_t kP = 4;

struct Data {
  Vec x, y;
};
Data Make(std::int64_t n, std::uint32_t seed) {
  ngboost::Rng rng(seed);
  Data d;
  for (std::int64_t i = 0; i < n * kP; i++) d.x.push_back(rng.normal());
  for (std::int64_t i = 0; i < n; i++)
    d.y.push_back(d.x[static_cast<std::size_t>(i * kP)] + std::exp(0.4 * d.x[static_cast<std::size_t>(i * kP + 1)]) * rng.normal());
  return d;
}

// Laplace as a user would write it: params = (location, log scale).
struct MyLaplace : ngboost::Distribution {
  int throw_at = -1, calls = 0;
  std::int64_t n_params() const override { return 2; }
  void fit(const ngboost::Targets& t, std::int64_t n, double* p) override {
    double m = 0, s = 0;
    for (std::int64_t i = 0; i < n; i++) m += t.y[i] / static_cast<double>(n);
    for (std::int64_t i = 0; i < n; i++) s += std::fabs(t.y[i] - m) / static_cast<double>(n);
    p[0] = m;
    p[1] = std::log(s);
  }
  void score(const double* p, const ngboost::Targets& t, std::int64_t n, double* out) override {
    for (std::int64_t i = 0; i < n; i++)
      out[i] = std::log(2.0) + p[2 * i + 1] + std::fabs(t.y[i] - p[2 * i]) / std::exp(p[2 * i + 1]);
  }
  void d_score(const double* p, const ngboost::Targets& t, std::int64_t n, double* out) override {
    if (++calls == throw_at) throw std::domain_error("mine");
    for (std::int64_t i = 0; i < n; i++) {
      const double s = std::exp(p[2 * i + 1]), d = p[2 * i] - t.y[i];
      out[2 * i] = (d > 0 ? 1 : d < 0 ? -1 : 0) / s;
      out[2 * i + 1] = 1 - std::fabs(d) / s;
    }
  }
  bool has_sample() const override { return true; }
  void sample(const double* p, std::int64_t n, ngb_rng* rng, double* out) override {
    for (std::int64_t i = 0; i < n; i++) {
      const double u = ngb_rng_uniform(rng) - 0.5;
      out[i] = p[2 * i] - std::exp(p[2 * i + 1]) * (u < 0 ? -1 : 1) * std::log(1 - 2 * std::fabs(u));
    }
  }
  bool has_mean() const override { return true; }
  void mean(const double* p, std::int64_t n, double* out) override {
    for (std::int64_t i = 0; i < n; i++) out[i] = p[2 * i];
  }
};

// The best single split at zero, as a base learner.
struct Stump : ngboost::FittedLearner {
  std::int64_t feature = 0;
  double low = 0, high = 0;
  void predict(const float* const* x, std::int64_t n, std::int64_t, double* out) const override {
    for (std::int64_t i = 0; i < n; i++) out[i] = x[feature][i] > 0 ? high : low;
  }
  std::string save() const override {
    std::string s(sizeof(double) * 3, '\0');
    const double v[3] = {static_cast<double>(feature), low, high};
    std::memcpy(&s[0], v, sizeof v);
    return s;
  }
};
struct StumpLearner : ngboost::Learner {
  std::unique_ptr<ngboost::FittedLearner> fit(std::int64_t, const float* const* x, std::int64_t n, std::int64_t p,
                                              const double* g, const double*, std::uint32_t) override {
    auto best = std::make_unique<Stump>();
    double gain = -1;
    for (std::int64_t f = 0; f < p; f++) {
      double s[2] = {0, 0}, c[2] = {1e-9, 1e-9};
      for (std::int64_t i = 0; i < n; i++) {
        s[x[f][i] > 0] += g[i];
        c[x[f][i] > 0] += 1;
      }
      const double q = s[0] * s[0] / c[0] + s[1] * s[1] / c[1];
      if (q > gain) {
        gain = q;
        best->feature = f;
        best->low = s[0] / c[0];
        best->high = s[1] / c[1];
      }
    }
    return best;
  }
  std::unique_ptr<ngboost::FittedLearner> load(const std::string& s) override {
    double v[3];
    if (s.size() != sizeof v) throw std::runtime_error("bad stump");
    std::memcpy(v, s.data(), sizeof v);
    auto f = std::make_unique<Stump>();
    f->feature = static_cast<std::int64_t>(v[0]);
    f->low = v[1];
    f->high = v[2];
    return f;
  }
};

}  // namespace

int main() {
  const Data a = Make(800, 1), b = Make(400, 2);
  ngboost::Dataset train(a.x, kP), test(b.x, kP);
  train.target(a.y);
  test.target(b.y);
  const std::string path = "ngb_test_model.bin";

  // a fit, both engines
  for (const char* method : {"exact", "hist"}) {
    ngboost::Extras extras;
    extras.validation = &test;
    int seen = 0;
    extras.on_iteration = [&](std::int64_t i, double, double v) {
      CHECK(i == seen++ && std::isfinite(v));
      return true;
    };
    const ngboost::Options o{{"n_estimators", 60}, {"learning_rate", 0.1}, {"tree_method", method}};
    const auto model = ngboost::Model::train(o, train, extras);
    CHECK(seen == 60 && model.n_iterations() == 60 && model.n_params() == 2 && model.n_features() == kP);
    CHECK(model.val_loss().size() == 60 && model.train_loss().back() < model.train_loss().front() - 0.2);
    const Vec p = model.predict_params(test), mean = model.predict(test);
    CHECK(mean[7] == p[14]);
    CHECK(model.predict_params(test, 10) != p);
    const auto dist = model.distribution();
    const Vec q = dist.quantile(p, 0.8), back = dist.cdf(p, q), nll = dist.score(p, b.y);
    double covered = 0, total = 0;
    for (std::size_t i = 0; i < q.size(); i++) {
      CHECK(std::fabs(back[i] - 0.8) < 1e-12);
      total += nll[i];
    }
    const Vec inside = dist.quantile(model.predict_params(train), 0.8);
    for (std::size_t i = 0; i < inside.size(); i++) covered += a.y[i] <= inside[i];
    CHECK(covered / 800 > 0.76 && covered / 800 < 0.84);
    CHECK(std::fabs(total / 400 - model.score(test)) < 1e-12);
    double sum = 0;
    for (double v : model.feature_importances()) sum += v;
    CHECK(std::fabs(sum - 2) < 1e-12);
    model.save(path);
    auto again = ngboost::Model::load(path);
    CHECK(again.predict_params(test) == p);
    again.train_more(5, train);
    CHECK(again.n_iterations() == 65);
  }

  // every built-in distribution trains on data it can describe
  std::string names = ngboost::Dist::names() + ",";
  int trained = 0;
  for (std::size_t at = 0, end; (end = names.find(',', at)) != std::string::npos; at = end + 1) {
    const std::string name = names.substr(at, end - at);
    ngboost::Options o{{"distribution", name}, {"n_estimators", 5}};
    std::int64_t dim = 1;
    Vec y = a.y;
    if (name == "MultivariateNormal") {
      dim = 2;
      y.insert(y.end(), b.y.begin(), b.y.end());
      y.insert(y.end(), b.y.begin(), b.y.end());
    } else if (name == "Categorical") {
      for (std::size_t i = 0; i < y.size(); i++) y[i] = static_cast<double>(i % 3);
    } else if (name.find("Be") == 0 || name == "LogitNormal") {
      for (double& v : y) v = name == "Beta" ? 1 / (1 + std::exp(-v)) : (v > 0);
    } else if (name == "Poisson" || name == "NegativeBinomial") {
      for (double& v : y) v = std::floor(std::fabs(3 * v));
    } else {
      for (double& v : y) v = std::fabs(v) + 0.01;
    }
    if (name == "LogitNormal")
      for (std::size_t i = 0; i < y.size(); i++) y[i] = 1 / (1 + std::exp(-a.y[i]));
    ngboost::Dataset d(a.x, kP);
    d.target(y, dim);
    const auto m = ngboost::Model::train(o, d);
    for (double v : m.predict_params(d)) CHECK(std::isfinite(v));
    if (m.n_classes() > 0) {
      const Vec prob = m.predict_proba(d);
      double s = 0;
      for (std::int64_t c = 0; c < m.n_classes(); c++) s += prob[static_cast<std::size_t>(c)];
      CHECK(std::fabs(s - 1) < 1e-12);
    }
    CHECK(static_cast<std::int64_t>(m.predict(d).size()) == 800 * dim);
    ngboost::Rng rng(1);
    CHECK(static_cast<std::int64_t>(m.distribution().sample(m.predict_params(d), &rng).size()) == 800 * dim);
    trained++;
  }
  CHECK(trained == 24);

  // sparse input equals the same matrix, dense
  std::vector<std::int64_t> indptr{0}, indices;
  Vec values, dense = a.x;
  for (std::size_t i = 0; i < dense.size(); i++) {
    if (i % 3 == 0) dense[i] = 0;
    if (dense[i] != 0) {
      indices.push_back(static_cast<std::int64_t>(i % kP));
      values.push_back(dense[i]);
    }
    if (i % kP == kP - 1) indptr.push_back(static_cast<std::int64_t>(indices.size()));
  }
  auto sparse = ngboost::Dataset::csr(indptr, indices, values, kP);
  ngboost::Dataset full(dense, kP);
  sparse.target(a.y);
  full.target(a.y);
  const ngboost::Options hist{{"n_estimators", 10}, {"tree_method", "hist"}};
  CHECK(ngboost::Model::train(hist, sparse).predict(full) == ngboost::Model::train(hist, full).predict(sparse));
  CHECK(ngboost::Model::train({{"n_estimators", 10}}, sparse).n_iterations() == 10);

  // custom distribution and learner; their exceptions come through
  auto laplace = std::make_shared<MyLaplace>();
  ngboost::Extras custom;
  custom.distribution = laplace;
  custom.learner = std::make_shared<StumpLearner>();
  const ngboost::Options few{{"n_estimators", 30}, {"learning_rate", 0.1}};
  auto mine = ngboost::Model::train(few, train, custom);
  CHECK(mine.train_loss().back() < mine.train_loss().front() - 0.05);
  CHECK(mine.predict(test)[3] == mine.predict_params(test)[6]);
  mine.save(path);
  CHECK(Has(Message([&] { ngboost::Model::load(path); }), "custom distribution"));
  CHECK(ngboost::Model::load(path, laplace, custom.learner).predict_params(test) == mine.predict_params(test));
  auto broken = std::make_shared<MyLaplace>();
  broken->throw_at = 3;
  custom.distribution = broken;
  CHECK(Message([&] { ngboost::Model::train(few, train, custom); }) == "mine");
  ngboost::Extras loud;
  loud.on_iteration = [](std::int64_t i, double, double) -> bool {
    if (i == 2) throw std::runtime_error("from the callback");
    return true;
  };
  CHECK(Message([&] { ngboost::Model::train(few, train, loud); }) == "from the callback");
  loud.on_iteration = [](std::int64_t i, double, double) { return i < 2; };
  CHECK(ngboost::Model::train(few, train, loud).n_iterations() == 3);

  // errors
  CHECK(Has(Message([] { ngboost::Options{{"nope", 1}}; }), "unknown option"));
  CHECK(Has(Message([&] { ngboost::Dataset(a.x, 7); }), "whole number"));
  CHECK(Has(Message([&] { ngboost::Dataset(a.x, kP).target({1.0}); }), "expected 800"));
  CHECK(Has(Message([] { ngboost::Model::load("/nonexistent"); }), "cannot open"));
  { std::ofstream(path, std::ios::binary) << "not a model at all, but long enough"; }
  CHECK(Has(Message([&] { ngboost::Model::load(path); }), "not a libngboost model"));
  // damaged models give an error or a usable model
  {
    const auto small = ngboost::Model::train({{"n_estimators", 3}, {"max_leaf_nodes", 4}}, train);
    std::int64_t size = 0;
    CHECK(ngb_model_to_bytes(small.get(), nullptr, 0, &size) == NGB_OK);
    std::string bytes(static_cast<std::size_t>(size), '\0');
    CHECK(ngb_model_to_bytes(small.get(), &bytes[0], size, &size) == NGB_OK);
    ngboost::Rng rng(4);
    int refused = 0;
    for (int i = 0; i < 1500; i++) {
      std::string b = bytes;
      if (i % 3 == 0) {
        b.resize(static_cast<std::size_t>(rng.uniform() * static_cast<double>(size)));
      } else {
        for (int k = 0; k < 3; k++)
          b[8 + static_cast<std::size_t>(rng.uniform() * static_cast<double>(size - 8))] = static_cast<char>(static_cast<unsigned char>(256 * rng.uniform()));
      }
      ngb_model* m = nullptr;
      if (ngb_model_from_bytes(b.data(), static_cast<std::int64_t>(b.size()), nullptr, nullptr, &m) != NGB_OK) {
        CHECK(m == nullptr);
        refused++;
        continue;
      }
      std::vector<double> out(static_cast<std::size_t>(400 * ngb_model_n_params(m)));
      ngb_model_predict_params(m, test.get(), 0, out.data());
      ngb_model_free(m);
    }
    CHECK(refused >= 500);
  }
  // every tree option
  for (const auto& o : {ngboost::Options{{"n_estimators", 4}, {"criterion", "absolute_error"}, {"max_leaf_nodes", 6}},
                        ngboost::Options{{"n_estimators", 4}, {"splitter", "random"}, {"max_features", "sqrt"}},
                        ngboost::Options{{"n_estimators", 4}, {"ccp_alpha", 0.01}, {"monotonic_cst", "1,0,0,-1"}}})
    for (const ngboost::Dataset* d : {&train, &sparse}) CHECK(ngboost::Model::train(o, *d).n_iterations() == 4);
  std::remove(path.c_str());
  CHECK(ngboost::device_available("cpu") && !ngboost::device_available("cuda:99"));
  std::printf("%d checks passed (libngboost %s)\n", checks, ngboost::version().c_str());
  return 0;
}
