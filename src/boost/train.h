// A fit from its parts: picks the loop (host or device) and sets up the
// histogram device. Shared by the Python module and by libngboost (src/api).
#pragma once

#include <memory>
#include <vector>

#include "boost/booster.h"
#include "boost/native_manifold.h"
#include "boost/tree_learner.h"
#include "core/device.h"

namespace ngb {

// The binned features on the device the histograms are built on.
// (`data` has dense or sparse features)
std::shared_ptr<HistContext> MakeHistContext(const DataRef& data, int max_bin, const DeviceSpec& device,
                                             int n_threads, Communicator* comm);

struct TrainJob {
  Model* model = nullptr;
  BoosterConfig config;
  Manifold* manifold = nullptr;
  // Set when the manifold is a native kernel: what a device needs to compute it.
  const KernelSpec* kernel = nullptr;
  const TargetStore* targets = nullptr;
  std::vector<BaseLearner*> learners;
  // Set when histogram trees are grown; hist_specs has one entry per such tree.
  HistContext* hist = nullptr;
  std::vector<ExactTreeSpec> hist_specs;
  DataRef train;
  const double* weight = nullptr;
  const DataRef* val = nullptr;
  const double* val_weight = nullptr;
  MT19937* rng = nullptr;
  MT19937* row_rng = nullptr;
};

struct TrainReport {
  bool on_device = false;  // scores, gradients and line search ran there as well
  intp host_gradient_steps = 0, gpu_repeats = 0;
};

FitOutput Train(const TrainJob& job, const FitHooks& hooks, TrainReport* report);

}  // namespace ngb
