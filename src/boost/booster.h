// The NGBoost boosting loop: a port of NGBoost.partial_fit / line_search /
// sample / fit_base / pred_param from ngboost/ngboost.py (Apache-2.0, the
// NGBoost authors), keeping its order of floating-point operations and of
// random draws.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "boost/interfaces.h"
#include "rng/mt19937.h"

namespace ngb {

class Communicator;
class DeviceTrainer;
struct HistContext;
struct ExactTreeSpec;

struct BoosterConfig {
  intp n_estimators = 500;
  double learning_rate = 0.01;
  double minibatch_frac = 1.0;
  double col_sample = 1.0;
  double tol = 1e-4;
  bool natural_gradient = true;
  bool use_early_stopping = false;  // early_stopping_rounds is not None
  intp early_stopping_rounds = 0;
  bool verbose = true;
  intp verbose_eval = 100;          // int(verbose_eval)
  int n_threads = 1;
  // Distributed run: this process holds a share of the rows. Losses, norms and
  // stopping decisions are then taken over all workers.
  Communicator* comm = nullptr;
};

struct IterationRecord {
  std::vector<std::unique_ptr<FittedLearner>> learners;  // one per parameter
  std::vector<intp> col_idx;
  std::vector<std::int64_t> seeds;  // seed drawn per learner, -1 if none
  double scale = 1.0;
  bool scale_is_int = true;  // the reference keeps an int until the first halving
};

struct Model {
  std::vector<double> init_params;
  std::vector<IterationRecord> iterations;
  intp n_params() const { return static_cast<intp>(init_params.size()); }
};

struct FitHooks {
  // Custom loss monitors; empty means "use the manifold's total_score".
  std::function<double(const RowSet& rows, const double* params, const double* weights)> train_monitor;
  std::function<double(const double* val_params)> val_monitor;
  // [iter ...] progress line.
  std::function<void(intp itr, double loss, double val_loss, double scale, double grad_norm)> on_verbose;
  // 0: early stopping achieved (value = best validation loss, itr = best iteration)
  // 1: gradient norm below tol (itr = current iteration)
  std::function<void(int kind, intp itr, double value)> on_message;
  // Called between iterations; lets the host check for interrupts.
  std::function<void()> on_iteration_end;
  // The kernels hit a floating-point error for the first time in a step of this
  // kind: "loss" (rows and parameters of the batch), "grad" or "val".
  std::function<void(const char* kind, const RowSet& rows, const double* params)> on_fp_error;
  // Fits all learners of an iteration at once (null: one after the other).
  // `grads` is (rows x K), row-major.
  std::function<std::vector<std::unique_ptr<FittedLearner>>(const FitBatch& batch, const double* grads, intp k,
                                                            const double* w, const std::vector<std::int64_t>& seeds)>
      fit_all;
};

struct FitOutput {
  enum Status { kOk = 0, kNonFiniteGradient = 1 };
  Status status = kOk;
  intp status_itr = -1;
  std::vector<intp> failed_col_idx;  // col_idx of the iteration that diverged
  std::vector<double> loss_list;
  std::vector<double> val_loss_list;
  bool has_best = false;
  intp best_val_loss_itr = -1;
  double best_val_loss = 0.0;
  // Wall-clock seconds spent in each part of the loop.
  double t_setup = 0.0, t_loss = 0.0, t_grad = 0.0, t_trees = 0.0, t_line_search = 0.0, t_update = 0.0;
};

// Raised for sampling requests NumPy's choice() refuses.
struct SampleError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// NGBoost.pred_param: params is (data.n x K), row-major. max_iter == 0 means all
// iterations. When on_stage is set it is called after each applied iteration.
void PredParam(const Model& model, double learning_rate, const DataRef& data, intp max_iter,
               int n_threads, double* params,
               const std::function<void(intp stage, const double* params)>& on_stage = nullptr);

// NGBoost.partial_fit's loop: appends cfg.n_estimators iterations to model.
FitOutput FitLoop(Model* model, const BoosterConfig& cfg, Manifold* manifold,
                  const std::vector<BaseLearner*>& learners, const DataRef& train,
                  const double* sample_weight, const DataRef* val, const double* val_weight,
                  MT19937* rng, const FitHooks& hooks, MT19937* row_rng = nullptr);
// rng draws what all workers must agree on (the columns of an iteration);
// row_rng, when given, draws this worker's own row subsample.

// The same loop with the parameters of every row, their gradients, the line
// search and the update kept on a device (see DeviceTrainer). The trees are
// histogram trees grown from that device's histograms. `specs` holds one tree
// specification per distribution parameter. A validation set is followed on
// the host. With cfg.comm, every worker of the group has to run this loop (the
// two loops exchange different messages).
FitOutput FitLoopOnDevice(Model* model, const BoosterConfig& cfg, HistContext* context,
                          DeviceTrainer* trainer, const std::vector<ExactTreeSpec>& specs,
                          const DataRef& train, const double* sample_weight, Manifold* manifold,
                          const DataRef* val, const double* val_weight, MT19937* rng,
                          const FitHooks& hooks, MT19937* row_rng = nullptr);

}  // namespace ngb
