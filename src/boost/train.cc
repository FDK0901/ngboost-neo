#include "boost/train.h"

#include "collective/communicator.h"
#include "core/parallel.h"
#include "tree/hist/hist_device.h"

namespace ngb {

std::shared_ptr<HistContext> MakeHistContext(const DataRef& data, int max_bin, const DeviceSpec& device,
                                             int n_threads, Communicator* comm) {
  auto context = std::make_shared<HistContext>();
  PoolScope pool(n_threads);
  context->binned = data.features != nullptr ? &data.features->EnsureBinned(max_bin, n_threads, comm)
                                             : &data.sparse->EnsureBinned(max_bin, n_threads, comm);
  context->comm = comm;
  switch (device.kind) {
#if defined(NGB_USE_CUDA) || defined(NGB_USE_HIP)
    case DeviceKind::kCuda:
    case DeviceKind::kRocm:
      context->device = MakeGpuHistDevice(device.ordinal, context->binned);
      break;
#endif
#if defined(NGB_USE_MLX)
    case DeviceKind::kMlx:
      context->device = MakeMlxHistDevice(context->binned);
      break;
#endif
    default:
      context->device = MakeCpuHistDevice(context->binned);
  }
  return context;
}

FitOutput Train(const TrainJob& job, const FitHooks& given, TrainReport* report) {
  BoosterConfig c = job.config;
  FitHooks hooks = given;
  if (c.comm != nullptr) {
    // A progress line takes a collective call (the norm of the gradient over all
    // workers), so the workers make it together or not at all. Those that were
    // not asked for progress stay silent.
    double any = c.verbose ? 1.0 : 0.0;
    c.comm->MaxF64(&any, 1);
    if (!c.verbose) {
      hooks.on_verbose = nullptr;
      hooks.on_message = nullptr;
    }
    c.verbose = any != 0.0;
    if (!hooks.on_verbose) hooks.on_verbose = [](intp, double, double, double, double) {};
  }
  Manifold* manifold = job.manifold;
  const DataRef& train = job.train;
  const double* w = job.weight;
  const intp k = manifold->n_params();
  // Everything per-row can stay on the device when the device has a trainer for
  // this distribution, every tree is a histogram tree and nothing calls back.
  const intp sample = static_cast<intp>(c.minibatch_frac * static_cast<double>(train.n));
  const bool candidate = job.hist != nullptr && job.kernel != nullptr &&
                         static_cast<intp>(job.hist_specs.size()) == k && !hooks.train_monitor &&
                         !hooks.val_monitor && train.n > 0 &&
                         (c.minibatch_frac == 1.0 || (sample >= 1 && sample <= train.n));
  std::unique_ptr<DeviceTrainer> trainer;
  if (candidate) {
    PoolScope pool(c.n_threads);
    std::vector<double> start(static_cast<size_t>(train.n * k));
    PredParam(*job.model, c.learning_rate, train, 0, c.n_threads, start.data());
    Targets targets;
    targets.y = job.targets->y;
    targets.label = job.targets->label;
    targets.event = job.targets->event;
    targets.y_dim = job.targets->y_dim;
    HostGradient host_gradient = [manifold, &train](const intp* rows, intp n_rows, const double* params, bool natural,
                                                    double* grads) {
      RowSet set;
      set.idx = rows;
      set.n = n_rows;
      manifold->Grad(train, set, params, natural, grads);
    };
    HostScoreSum host_score = [manifold, &train, w](const intp* rows, intp n_rows, const double* params) {
      RowSet set;
      set.idx = rows;
      set.n = n_rows;
      std::vector<double> wb;
      if (w != nullptr && rows != nullptr) {
        wb.resize(static_cast<size_t>(n_rows));
        for (intp i = 0; i < n_rows; i++) wb[static_cast<size_t>(i)] = w[rows[i]];
      }
      double num = 0.0, den = 0.0;
      manifold->ScoreSums(train, set, params, wb.empty() ? w : wb.data(), &num, &den);
      return num;
    };
    trainer = job.hist->device->NewTrainer(*job.kernel, train.n, targets, w, start.data(), std::move(host_gradient),
                                           std::move(host_score));
  }
  if (c.comm != nullptr) {
    // The two loops exchange different messages, so the workers of a group use
    // the device loop only if every one of them can.
    double cannot = trainer ? 0.0 : 1.0;
    c.comm->MaxF64(&cannot, 1);
    if (cannot != 0.0) trainer.reset();
  }
  if (!trainer)
    return FitLoop(job.model, c, manifold, job.learners, train, w, job.val, job.val_weight, job.rng, hooks,
                   job.row_rng);
  FitOutput out = FitLoopOnDevice(job.model, c, job.hist, trainer.get(), job.hist_specs, train, w, manifold, job.val,
                                  job.val_weight, job.rng, hooks, job.row_rng);
  report->on_device = true;
  report->host_gradient_steps = trainer->host_gradient_steps();
  report->gpu_repeats = trainer->gpu_repeats();
  return out;
}

}  // namespace ngb
