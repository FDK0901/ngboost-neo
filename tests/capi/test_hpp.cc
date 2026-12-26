// The C++ interface (include/ngboost.hpp), run without Python.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <thread>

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

using OptionList = std::vector<std::pair<std::string, ngboost::Value>>;
using Adjust = std::function<void(int rank, ngboost::Options*, ngboost::Extras*)>;

// One model per shard, each trained in its own thread as a worker of one group.
// Processes on other machines would do the same.
std::vector<std::unique_ptr<ngboost::Model>> Together(const OptionList& options,
                                                      const std::vector<const ngboost::Dataset*>& shards,
                                                      std::vector<std::string>* errors, const Adjust& adjust = nullptr) {
  const int n = static_cast<int>(shards.size());
  ngboost::Tracker tracker(n, 0, 60);
  std::vector<std::unique_ptr<ngboost::Model>> models(shards.size());
  errors->assign(shards.size(), "");
  std::vector<std::thread> threads;
  for (int r = 0; r < n; r++)
    threads.emplace_back([&, r] {
      try {
        ngboost::Options o;
        for (const auto& kv : options) o.set(kv.first, kv.second);
        o.set("n_workers", n).set("worker_rank", r).set("tracker_port", tracker.port()).set("n_threads", 2);
        ngboost::Extras extras;
        if (adjust) adjust(r, &o, &extras);
        models[static_cast<std::size_t>(r)] =
            std::make_unique<ngboost::Model>(ngboost::Model::train(o, *shards[static_cast<std::size_t>(r)], extras));
      } catch (const std::exception& e) {
        (*errors)[static_cast<std::size_t>(r)] = e.what();
      }
    });
  for (std::thread& t : threads) t.join();
  bool failed = false;
  for (const std::string& e : *errors) failed = failed || !e.empty();
  if (!failed) tracker.wait();
  return models;
}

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
    CHECK(model.predict_params(test, 60) == p && model.predict_params(test, 1000) == p && model.predict_params(test, -5) == p);
    {  // no iteration: the starting distribution, as the reference's max_iter=0
      const Vec start = model.predict_params(test, 0), init = model.init_params();
      CHECK(start.size() == p.size() && start[0] == init[0] && start[1] == init[1] && start[start.size() - 1] == init[1]);
      CHECK(model.predict(test, 0)[0] == model.predict(test, 0)[5]);
    }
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

  // ---- distributed: three workers hold the rows of `train` between them ----
  {
    const std::size_t cut[4] = {0, 250, 300, 800};
    std::vector<ngboost::Dataset> parts;
    Vec weights(800);
    for (std::size_t i = 0; i < 800; i++) weights[i] = 0.5 + static_cast<double>(i % 5);
    for (int r = 0; r < 3; r++) {
      parts.emplace_back(Vec(a.x.begin() + static_cast<std::ptrdiff_t>(cut[r] * kP), a.x.begin() + static_cast<std::ptrdiff_t>(cut[r + 1] * kP)), kP);
      parts.back().target(Vec(a.y.begin() + static_cast<std::ptrdiff_t>(cut[r]), a.y.begin() + static_cast<std::ptrdiff_t>(cut[r + 1])));
    }
    const std::vector<const ngboost::Dataset*> shards{&parts[0], &parts[1], &parts[2]};
    std::vector<std::string> errors;
    auto same = [&](const std::vector<std::unique_ptr<ngboost::Model>>& models) {
      for (const std::string& e : errors) CHECK(e.empty());
      for (const auto& m : models) CHECK(m->predict_params(test) == models[0]->predict_params(test));
    };

    // the model of one process with the same rows, bit for bit
    const OptionList common{{"n_estimators", 25}, {"learning_rate", 0.1}, {"col_sample", 0.7}, {"tree_method", "hist"}};
    auto models = Together(common, shards, &errors);
    same(models);
    ngboost::Options single;
    for (const auto& kv : common) single.set(kv.first, kv.second);
    const auto one = ngboost::Model::train(single, train);
    CHECK(models[0]->predict_params(test) == one.predict_params(test));
    CHECK(std::fabs(models[1]->train_loss().back() - one.train_loss().back()) < 1e-9);
    models[2]->save(path);
    CHECK(ngboost::Model::load(path).predict_params(test) == one.predict_params(test));

    // every worker holds out rows of its own while the columns are sampled; a
    // verbose worker among quiet ones; rows sampled on every worker
    int lines = 0;
    models = Together({{"n_estimators", 60}, {"learning_rate", 0.3}, {"col_sample", 0.5}, {"minibatch_frac", 0.8},
                       {"early_stopping_rounds", 4}, {"verbose_eval", 1}},
                      shards, &errors, [&](int rank, ngboost::Options* o, ngboost::Extras* extras) {
                        o->set("verbose", rank == 1);
                        extras->log = [&lines](const char*) { lines++; };
                      });
    same(models);
    CHECK(models[0]->n_iterations() < 60 && models[0]->best_iteration() >= 0 && lines >= models[0]->n_iterations() - 1);
    CHECK(models[2]->val_loss() == models[0]->val_loss());

    // one worker is watched and stops the fit: they all stop there
    models = Together(common, shards, &errors, [](int rank, ngboost::Options*, ngboost::Extras* extras) {
      if (rank == 2) extras->on_iteration = [](std::int64_t i, double, double) { return i < 6; };
    });
    same(models);
    for (const auto& m : models) CHECK(m->n_iterations() == 7);

    // classes that one worker has never seen; a custom distribution on every worker
    std::vector<ngboost::Dataset> labelled;
    for (int r = 0; r < 3; r++) {
      labelled.emplace_back(Vec(a.x.begin() + static_cast<std::ptrdiff_t>(cut[r] * kP), a.x.begin() + static_cast<std::ptrdiff_t>(cut[r + 1] * kP)), kP);
      Vec y;
      for (std::size_t i = cut[r]; i < cut[r + 1]; i++) y.push_back(r == 1 ? static_cast<double>(i % 2) : static_cast<double>(i % 4));
      labelled.back().target(y);
    }
    models = Together({{"distribution", "Categorical"}, {"n_estimators", 8}}, {&labelled[0], &labelled[1], &labelled[2]}, &errors);
    same(models);
    CHECK(models[1]->n_classes() == 4);
    models = Together({{"n_estimators", 10}, {"learning_rate", 0.1}}, shards, &errors,
                      [](int, ngboost::Options*, ngboost::Extras* extras) { extras->distribution = std::make_shared<MyLaplace>(); });
    same(models);
    CHECK(models[0]->train_loss().back() < models[0]->train_loss().front());

    // one worker cannot go on: all of them end with an error, none waits
    ngboost::Dataset narrow(Vec(300, 1.0), 3);
    narrow.target(Vec(100, 0.5));
    Together(common, {&parts[0], &narrow, &parts[2]}, &errors);
    for (const std::string& e : errors) CHECK(!e.empty());
    CHECK(Has(errors[1], "different numbers of features"));
    Together(common, shards, &errors, [](int rank, ngboost::Options*, ngboost::Extras* extras) {
      if (rank == 0) extras->on_iteration = [](std::int64_t i, double, double) -> bool {
        if (i == 3) throw std::runtime_error("worker 0 gives up");
        return true;
      };
    });
    CHECK(errors[0] == "worker 0 gives up" && !errors[1].empty() && !errors[2].empty());
    CHECK(Has(Message([&] { ngboost::Model::train({{"n_workers", 2}, {"worker_rank", 2}}, train); }), "below n_workers"));
  }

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
      ngb_model_predict_params(m, test.get(), -1, out.data());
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
