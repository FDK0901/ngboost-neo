// The estimator behind libngboost: data, options, custom code, a fitted model,
// and its file format. include/ngboost.h is the C interface to it.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "api/distribution.h"
#include "boost/booster.h"
#include "data/features.h"
#include "data/sparse.h"
#include "ngboost.h"
#include "rng/legacy.h"

namespace ngb {

class Communicator;

namespace api {

// An error with the code the C interface returns for it.
struct Error : std::runtime_error {
  Error(int c, const std::string& what) : std::runtime_error(what), code(c) {}
  int code;
};

struct Dataset {
  intp n = 0, p = 0;
  FeatureMatrix features;  // empty when sparse
  bool is_sparse = false;
  SparseMatrix sparse;
  std::vector<double> y;  // n * y_dim
  intp y_dim = 0;         // 0: no targets
  std::vector<std::uint8_t> event;
  std::vector<double> weight;

  static std::unique_ptr<Dataset> Dense(const double* x, const float* x32, intp n, intp p);
  static std::unique_ptr<Dataset> Csr(const std::int64_t* indptr, const std::int64_t* indices, const double* data,
                                      intp n, intp p);
  std::unique_ptr<Dataset> Rows(const std::vector<std::int64_t>& rows) const;
  // The sparse features as a dense matrix (for histograms).
  FeatureMatrix Densify(int n_threads) const;
};

// All options by name (include/ngboost.h documents them).
struct Options {
  std::map<std::string, std::string> values;
  void Set(const std::string& key, const std::string& value);  // checks both
};

struct Learner;  // the user's base learner

struct Estimator {
  DistSpec dist;
  bool custom_dist = false;
  ngb_distribution custom{};
  std::shared_ptr<Learner> learner;  // null: trees
  Options options;
  Model model;
  double learning_rate = 0.01;
  intp n_features = 0;
  intp y_dim = 1;
  MT19937 rng;
  LegacyRandom sampler;
  bool has_best = false;
  intp best_iteration = -1;
  std::vector<double> train_loss, val_loss;
  bool on_device = false;

  bool native() const { return !custom_dist; }
  // With the option n_workers: as one worker of a distributed fit.
  void Fit(const Dataset& train, const Dataset* val, const ngb_callbacks* callbacks);
  void PredictParams(const Dataset& x, intp max_iter, int n_threads, double* out) const;
  double Score(const Dataset& data, intp max_iter, int n_threads) const;
  void Mean(const double* params, intp n, double* out) const;
  // n_params x n_features; false for models that hold custom learners.
  bool FeatureImportances(double* out) const;
  std::string Save() const;
  static std::unique_ptr<Estimator> Load(const std::string& bytes, const ngb_distribution* dist,
                                         const ngb_learner* learner);
};

// `comm`: the group of workers this fit is a part of, or null.
void FitWith(Estimator* e, Communicator* comm, const Dataset& train, const Dataset* val,
             const ngb_callbacks* callbacks);

std::unique_ptr<Estimator> NewEstimator(const Options& options, const ngb_distribution* dist,
                                        const ngb_learner* learner);
std::unique_ptr<DistKernel> CustomKernel(const ngb_distribution& d, intp y_dim);
int DefaultThreads(const Options& options);

}  // namespace api
}  // namespace ngb
