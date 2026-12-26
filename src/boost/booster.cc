#include "boost/booster.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#include "boost/tree_learner.h"
#include "collective/communicator.h"
#include "core/parallel.h"
#include "numerics/reduce.h"

namespace ngb {

namespace {

const double kInf = std::numeric_limits<double>::infinity();

// Adds the time since it was created (or last read) to a counter.
class Stopwatch {
 public:
  Stopwatch() : last_(std::chrono::steady_clock::now()) {}
  void Lap(double* into) {
    auto now = std::chrono::steady_clock::now();
    *into += std::chrono::duration<double>(now - last_).count();
    last_ = now;
  }

 private:
  std::chrono::steady_clock::time_point last_;
};

// np.linalg.norm(a, axis=1): sqrt(add.reduce(a * a, axis=1)).
void RowNorms(const double* a, intp n, intp k, double* out) {
  double buf[16];
  std::vector<double> big;
  double* s = buf;
  if (k > 16) {
    big.resize(static_cast<size_t>(k));
    s = big.data();
  }
  for (intp i = 0; i < n; i++) {
    const double* row = a + i * k;
    for (intp j = 0; j < k; j++) s[j] = row[j] * row[j];
    out[i] = std::sqrt(NpSum(s, k));
  }
}

// np.mean(np.linalg.norm(a, axis=1))
double MeanRowNorm(const double* a, intp n, intp k, std::vector<double>* scratch) {
  scratch->resize(static_cast<size_t>(n));
  RowNorms(a, n, k, scratch->data());
  return NpMean(scratch->data(), n);
}

bool AllFinite(const double* a, intp n) {
  for (intp i = 0; i < n; i++)
    if (!std::isfinite(a[i])) return false;
  return true;
}

struct LineSearchResult {
  double scale;
  std::int64_t is_int;  // 64-bit so the struct has no padding when broadcast
};

using ScoreFn = std::function<double(const double* params)>;
using NormFn = std::function<double(const double* resids)>;

// NGBoost.line_search. `score` is total_score at the given batch parameters and
// `mean_norm` the mean row norm of a residual matrix.
LineSearchResult LineSearch(const ScoreFn& score, const NormFn& mean_norm, const double* resids,
                            const double* start, intp n, intp k, double tol) {
  const size_t nk = static_cast<size_t>(n * k);
  double loss_init = score(start);
  double scale = 1.0;
  std::int64_t is_int = 1;
  std::vector<double> scaled(nk), trial(nk);

  auto evaluate = [&](double s, double* loss, double* norm) {
    for (size_t i = 0; i < nk; i++) scaled[i] = resids[i] * s;
    for (size_t i = 0; i < nk; i++) trial[i] = start[i] - scaled[i];
    *loss = score(trial.data());
    if (norm != nullptr) *norm = mean_norm(scaled.data());
  };

  // first scale up
  while (true) {
    double loss;
    evaluate(scale, &loss, nullptr);
    if (!std::isfinite(loss) || loss > loss_init || scale > 256) break;
    scale = scale * 2;
  }
  // then scale down
  while (true) {
    double loss, norm;
    evaluate(scale, &loss, &norm);
    if (norm < tol) break;
    if (std::isfinite(loss) && loss < loss_init) break;
    scale = scale * 0.5;
    is_int = 0;
  }
  return {scale, is_int};
}

// np.min(np.array(v[-rounds:])), NaN-propagating like np.min.
double MinOfTail(const std::vector<double>& v, intp rounds) {
  size_t len = v.size();
  size_t start;
  if (rounds > 0) {
    start = static_cast<size_t>(rounds) >= len ? 0 : len - static_cast<size_t>(rounds);
  } else if (rounds == 0) {
    start = 0;
  } else {
    start = static_cast<size_t>(-rounds) >= len ? len : static_cast<size_t>(-rounds);
  }
  if (start >= len) {
    throw std::invalid_argument(
        "zero-size array to reduction operation minimum which has no identity");
  }
  double m = v[start];
  for (size_t i = start + 1; i < len; i++) {
    if (std::isnan(m)) break;
    if (std::isnan(v[i]) || v[i] < m) m = v[i];
  }
  return m;
}

}  // namespace

void PredParam(const Model& model, double learning_rate, const DataRef& data, intp max_iter,
               int n_threads, double* params,
               const std::function<void(intp stage, const double* params)>& on_stage) {
  PoolScope pool(n_threads);
  const intp n = data.n, k = model.n_params();
  for (intp i = 0; i < n; i++)
    for (intp j = 0; j < k; j++) params[i * k + j] = 1.0 * model.init_params[static_cast<size_t>(j)];
  std::vector<double> pred(static_cast<size_t>(n));
  intp stage = 0;
  for (const IterationRecord& it : model.iterations) {
    if (max_iter != 0 && stage == max_iter) break;
    const double s = it.scale;
    for (intp j = 0; j < k; j++) {
      it.learners[static_cast<size_t>(j)]->PredictAll(data, it.col_idx.data(),
                                                      static_cast<intp>(it.col_idx.size()),
                                                      n_threads, pred.data());
      // params -= self.learning_rate * resids * s
      for (intp i = 0; i < n; i++) params[i * k + j] -= (learning_rate * pred[static_cast<size_t>(i)]) * s;
    }
    stage++;
    if (on_stage) on_stage(stage, params);
  }
}

FitOutput FitLoop(Model* model, const BoosterConfig& cfg, Manifold* manifold,
                  const std::vector<BaseLearner*>& learners, const DataRef& train,
                  const double* sample_weight, const DataRef* val, const double* val_weight,
                  MT19937* rng, const FitHooks& hooks, MT19937* row_rng) {
  FitOutput out;
  const intp n = train.n, p = train.p, k = manifold->n_params();
  const int nt = cfg.n_threads;
  PoolScope pool(nt);
  Stopwatch watch;
  Communicator* comm = cfg.comm;
  if (row_rng == nullptr) row_rng = rng;

  // total_score and the mean row norm, over this process or over all workers.
  std::vector<double> norm_scratch;
  auto total_score = [&](const DataRef& d, const RowSet& r, const double* prm, const double* w) {
    if (comm == nullptr) return manifold->TotalScore(d, r, prm, w);
    double s[2];
    manifold->ScoreSums(d, r, prm, w, &s[0], &s[1]);
    comm->SumF64(s, 2);
    if (s[1] == 0.0) throw ZeroWeightError();
    return s[0] / s[1];
  };
  auto mean_row_norm = [&](const double* a, intp rows_n) {
    if (comm == nullptr) return MeanRowNorm(a, rows_n, k, &norm_scratch);
    norm_scratch.resize(static_cast<size_t>(rows_n));
    RowNorms(a, rows_n, k, norm_scratch.data());
    double s[2] = {rows_n > 0 ? NpSum(norm_scratch.data(), rows_n) : 0.0, static_cast<double>(rows_n)};
    comm->SumF64(s, 2);
    return s[0] / s[1];
  };

  // NumPy would warn the first time a step of each kind goes wrong.
  bool told_loss = false, told_grad = false, told_val = false;
  auto fp_check = [&](const char* kind, bool* told, const RowSet& r, const double* prm) {
    if (manifold->TakeFpError() && hooks.on_fp_error && !*told) {
      *told = true;
      hooks.on_fp_error(kind, r, prm);
    }
  };

  std::vector<double> params(static_cast<size_t>(n * k));
  PredParam(*model, cfg.learning_rate, train, 0, nt, params.data());

  std::vector<double> val_params;
  double best_val_loss = kInf;
  if (val != nullptr) {
    val_params.resize(static_cast<size_t>(val->n * k));
    PredParam(*model, cfg.learning_rate, *val, 0, nt, val_params.data());
  }

  // any_native: some learner reads the raw float32 batch columns.
  bool any_native = false, all_native = true;
  for (BaseLearner* l : learners) {
    if (l->WantsRawColumns()) any_native = true;
    if (!l->WantsNativeBatch() || !l->Concurrent()) all_native = false;
  }

  std::vector<intp> all_cols(static_cast<size_t>(p));
  for (intp j = 0; j < p; j++) all_cols[static_cast<size_t>(j)] = j;

  std::vector<double> p_batch, w_batch, grads, proj, g_col, pred;
  std::vector<float> x_batch;
  std::vector<const float*> batch_cols;
  std::vector<std::uint8_t> batch_mask;
  // Presorted orders for the exact trees (built once per dataset).
  const ExactIndex* exact_index = nullptr;
  if (any_native && train.features != nullptr) exact_index = &train.features->EnsureExactIndex(nt);
  std::vector<const std::uint32_t*> batch_sorted;
  std::vector<std::vector<std::uint32_t>> batch_sorted_store;
  std::vector<std::uint32_t> row_position;

  const intp first_itr = static_cast<intp>(model->iterations.size());
  watch.Lap(&out.t_setup);
  for (intp itr = first_itr; itr < cfg.n_estimators + first_itr; itr++) {
    // ---- NGBoost.sample ----
    std::vector<intp> idxs;
    bool all_rows = true;
    if (cfg.minibatch_frac != 1.0) {
      intp sample_size = static_cast<intp>(cfg.minibatch_frac * static_cast<double>(n));
      if (sample_size > n)
        throw SampleError("Cannot take a larger sample than population when 'replace=False'");
      if (sample_size < 0) throw SampleError("Negative dimensions are not allowed");
      idxs = row_rng->ChoiceNoReplace(n, sample_size);
      all_rows = false;
    }
    std::vector<intp> col_idx;
    if (cfg.col_sample != 1.0) {
      intp col_size = 0;
      if (cfg.col_sample > 0.0) {
        col_size = static_cast<intp>(cfg.col_sample * static_cast<double>(p));
        if (col_size < 1) col_size = 1;
      }
      if (col_size > p)
        throw SampleError("Cannot take a larger sample than population when 'replace=False'");
      col_idx = rng->ChoiceNoReplace(p, col_size);
    } else {
      col_idx = all_cols;
    }
    const intp nb = all_rows ? n : static_cast<intp>(idxs.size());
    const intp n_cols = static_cast<intp>(col_idx.size());
    RowSet rows;
    rows.idx = all_rows ? nullptr : idxs.data();
    rows.n = nb;

    const double* wb = nullptr;
    if (sample_weight != nullptr) {
      if (all_rows) {
        wb = sample_weight;
      } else {
        w_batch.resize(static_cast<size_t>(nb));
        for (intp i = 0; i < nb; i++) w_batch[static_cast<size_t>(i)] = sample_weight[idxs[static_cast<size_t>(i)]];
        wb = w_batch.data();
      }
    }
    const double* pb = params.data();
    if (!all_rows) {
      p_batch.resize(static_cast<size_t>(nb * k));
      for (intp i = 0; i < nb; i++)
        std::memcpy(p_batch.data() + i * k, params.data() + idxs[static_cast<size_t>(i)] * k,
                    sizeof(double) * static_cast<size_t>(k));
      pb = p_batch.data();
    }

    // ---- loss and gradient ----
    double loss = hooks.train_monitor ? hooks.train_monitor(rows, pb, wb)
                                      : total_score(train, rows, pb, wb);
    fp_check("loss", &told_loss, rows, pb);
    out.loss_list.push_back(loss);
    watch.Lap(&out.t_loss);

    grads.resize(static_cast<size_t>(nb * k));
    manifold->Grad(train, rows, pb, cfg.natural_gradient, grads.data());
    fp_check("grad", &told_grad, rows, pb);
    double not_finite = AllFinite(grads.data(), nb * k) ? 0.0 : 1.0;
    if (comm != nullptr) comm->MaxF64(&not_finite, 1);
    if (not_finite != 0.0) {
      out.status = FitOutput::kNonFiniteGradient;
      out.status_itr = itr;
      out.failed_col_idx = col_idx;
      return out;
    }

    watch.Lap(&out.t_grad);

    // ---- NGBoost.fit_base ----
    FitBatch batch;
    batch.data = train;
    batch.rows = rows;
    batch.col_idx = col_idx.data();
    batch.n_cols = n_cols;
    SparseMatrix sparse_batch;
    if (any_native && train.sparse != nullptr) {
      sparse_batch = train.sparse->Select(rows.idx, nb, col_idx.data(), n_cols);
      batch.sparse = &sparse_batch;
    }
    if (any_native && train.features != nullptr) {
      const FeatureMatrix& fm = *train.features;
      batch_cols.resize(static_cast<size_t>(n_cols));
      batch_mask.assign(static_cast<size_t>(n_cols), 0);
      bool any_missing = false;
      if (all_rows) {
        for (intp j = 0; j < n_cols; j++) {
          size_t c = static_cast<size_t>(col_idx[static_cast<size_t>(j)]);
          batch_cols[static_cast<size_t>(j)] = fm.cols[c];
          batch_mask[static_cast<size_t>(j)] = fm.col_has_nan[c];
          if (fm.col_has_nan[c]) any_missing = true;
        }
      } else {
        x_batch.resize(static_cast<size_t>(nb * n_cols));
        ParallelFor(n_cols, nt, 1, [&](intp jb, intp je) {
          for (intp j = jb; j < je; j++) {
            size_t c = static_cast<size_t>(col_idx[static_cast<size_t>(j)]);
            const float* src = fm.cols[c];
            float* dst = x_batch.data() + j * nb;
            bool has_nan = false;
            for (intp i = 0; i < nb; i++) {
              float v = src[idxs[static_cast<size_t>(i)]];
              dst[i] = v;
              if (v != v) has_nan = true;
            }
            batch_cols[static_cast<size_t>(j)] = dst;
            batch_mask[static_cast<size_t>(j)] = has_nan ? 1 : 0;
          }
        });
        for (intp j = 0; j < n_cols; j++)
          if (batch_mask[static_cast<size_t>(j)]) any_missing = true;
      }
      batch.cols = batch_cols.data();
      batch.missing_mask = any_missing ? batch_mask.data() : nullptr;

      // Sorted orders of this batch for the columns whose values are all different.
      batch_sorted.assign(static_cast<size_t>(n_cols), nullptr);
      if (all_rows) {
        for (intp j = 0; j < n_cols; j++) {
          size_t c = static_cast<size_t>(col_idx[static_cast<size_t>(j)]);
          if (exact_index->distinct[c]) batch_sorted[static_cast<size_t>(j)] = exact_index->order[c].data();
        }
      } else if (nb >= 2) {
        // A subset of rows keeps the order: filter the full one.
        const std::uint32_t kAbsent = std::numeric_limits<std::uint32_t>::max();
        row_position.assign(static_cast<size_t>(n), kAbsent);
        for (intp i = 0; i < nb; i++)
          row_position[static_cast<size_t>(idxs[static_cast<size_t>(i)])] = static_cast<std::uint32_t>(i);
        batch_sorted_store.resize(static_cast<size_t>(n_cols));
        ParallelTasks(n_cols, nt, [&](intp j) {
          size_t c = static_cast<size_t>(col_idx[static_cast<size_t>(j)]);
          if (!exact_index->distinct[c]) return;
          auto& dst = batch_sorted_store[static_cast<size_t>(j)];
          dst.resize(static_cast<size_t>(nb));
          const std::uint32_t* full = exact_index->order[c].data();
          intp q = 0;
          for (intp r = 0; r < n; r++) {
            std::uint32_t pos = row_position[full[r]];
            if (pos != kAbsent) dst[static_cast<size_t>(q++)] = pos;
          }
          batch_sorted[static_cast<size_t>(j)] = dst.data();
        });
      }
      batch.sorted = batch_sorted.data();
    }
    batch.n_threads = nt;
    batch.batch_id = static_cast<std::uint64_t>(itr);

    // One seed per learner that has no random_state of its own, drawn in order.
    std::vector<std::int64_t> seeds(static_cast<size_t>(k), -1);
    for (intp j = 0; j < k; j++) {
      if (learners[static_cast<size_t>(j)]->NeedsSeed())
        seeds[static_cast<size_t>(j)] = rng->RandInt(0, 2147483647);
    }

    IterationRecord rec;
    rec.learners.resize(static_cast<size_t>(k));
    rec.seeds = seeds;
    proj.resize(static_cast<size_t>(nb * k));
    auto fit_one = [&](intp j, std::vector<double>* g_scratch, std::vector<double>* pred_scratch) {
      g_scratch->resize(static_cast<size_t>(nb));
      for (intp i = 0; i < nb; i++) (*g_scratch)[static_cast<size_t>(i)] = grads[static_cast<size_t>(i * k + j)];
      rec.learners[static_cast<size_t>(j)] =
          learners[static_cast<size_t>(j)]->Fit(batch, g_scratch->data(), wb, seeds[static_cast<size_t>(j)]);
      pred_scratch->resize(static_cast<size_t>(nb));
      rec.learners[static_cast<size_t>(j)]->PredictBatch(batch, pred_scratch->data());
      for (intp i = 0; i < nb; i++) proj[static_cast<size_t>(i * k + j)] = (*pred_scratch)[static_cast<size_t>(i)];
    };
    if (hooks.fit_all) {
      rec.learners = hooks.fit_all(batch, grads.data(), k, wb, seeds);
      pred.resize(static_cast<size_t>(nb));
      for (intp j = 0; j < k; j++) {
        rec.learners[static_cast<size_t>(j)]->PredictBatch(batch, pred.data());
        for (intp i = 0; i < nb; i++) proj[static_cast<size_t>(i * k + j)] = pred[static_cast<size_t>(i)];
      }
    } else if (all_native && nt > 1 && k > 1) {
      ParallelTasks(k, nt, [&](intp j) {
        std::vector<double> g_local, pred_local;
        fit_one(j, &g_local, &pred_local);
      });
    } else {
      for (intp j = 0; j < k; j++) fit_one(j, &g_col, &pred);
    }

    watch.Lap(&out.t_trees);

    // ---- line search ----
    LineSearchResult ls = LineSearch(
        [&](const double* prm) { return total_score(train, rows, prm, wb); },
        [&](const double* r) { return mean_row_norm(r, nb); }, proj.data(), pb, nb, k, cfg.tol);
    if (comm != nullptr) comm->Broadcast(&ls, sizeof(ls));  // rank 0 decides
    manifold->TakeFpError();  // the reference silences the line search
    rec.scale = ls.scale;
    rec.scale_is_int = ls.is_int != 0;
    rec.col_idx = col_idx;
    const double scale = ls.scale;
    watch.Lap(&out.t_line_search);

    // ---- params -= learning_rate * scale * predictions on all rows ----
    const double step = cfg.learning_rate * scale;
    pred.resize(static_cast<size_t>(n));
    for (intp j = 0; j < k; j++) {
      if (all_rows) {
        for (intp i = 0; i < n; i++) params[static_cast<size_t>(i * k + j)] -= step * proj[static_cast<size_t>(i * k + j)];
      } else {
        rec.learners[static_cast<size_t>(j)]->PredictAll(train, col_idx.data(), n_cols, nt, pred.data());
        for (intp i = 0; i < n; i++) params[static_cast<size_t>(i * k + j)] -= step * pred[static_cast<size_t>(i)];
      }
    }

    model->iterations.push_back(std::move(rec));
    const IterationRecord& done = model->iterations.back();

    double val_loss = 0.0;
    bool stop = false;
    if (val != nullptr) {
      const intp nv = val->n;
      std::vector<double> vpred(static_cast<size_t>(nv));
      for (intp j = 0; j < k; j++) {
        done.learners[static_cast<size_t>(j)]->PredictAll(*val, col_idx.data(), n_cols, nt, vpred.data());
        for (intp i = 0; i < nv; i++) val_params[static_cast<size_t>(i * k + j)] -= step * vpred[static_cast<size_t>(i)];
      }
      RowSet vrows;
      vrows.n = nv;
      val_loss = hooks.val_monitor ? hooks.val_monitor(val_params.data())
                                   : total_score(*val, vrows, val_params.data(), val_weight);
      fp_check("val", &told_val, vrows, val_params.data());
      out.val_loss_list.push_back(val_loss);
      if (val_loss < best_val_loss) {
        best_val_loss = val_loss;
        out.has_best = true;
        out.best_val_loss_itr = itr;
        out.best_val_loss = val_loss;
      }
      if (cfg.use_early_stopping &&
          static_cast<intp>(out.val_loss_list.size()) > cfg.early_stopping_rounds &&
          best_val_loss < MinOfTail(out.val_loss_list, cfg.early_stopping_rounds)) {
        if (cfg.verbose && hooks.on_message) hooks.on_message(0, out.best_val_loss_itr, best_val_loss);
        stop = true;
      }
    }

    watch.Lap(&out.t_update);
    if (stop) break;

    if (cfg.verbose && cfg.verbose_eval > 0 && itr % cfg.verbose_eval == 0 && hooks.on_verbose) {
      double grad_norm = mean_row_norm(grads.data(), nb) * scale;
      hooks.on_verbose(itr, loss, val_loss, scale, grad_norm);
    }

    if (mean_row_norm(proj.data(), nb) < cfg.tol) {
      if (cfg.verbose && hooks.on_message) hooks.on_message(1, itr, 0.0);
      break;
    }
    if (hooks.on_iteration_end) hooks.on_iteration_end();
  }
  return out;
}

FitOutput FitLoopOnDevice(Model* model, const BoosterConfig& cfg, HistContext* context,
                          DeviceTrainer* trainer, const std::vector<ExactTreeSpec>& specs,
                          const DataRef& train, const double* sample_weight, Manifold* manifold,
                          const DataRef* val, const double* val_weight, MT19937* rng,
                          const FitHooks& hooks, MT19937* row_rng) {
  FitOutput out;
  const intp n = train.n, p = train.p, k = trainer->n_params();
  const int nt = cfg.n_threads;
  PoolScope pool(nt);
  Stopwatch watch;
  const BinnedMatrix& binned = *context->binned;
  Communicator* comm = cfg.comm;
  if (row_rng == nullptr) row_rng = rng;

  // The validation score, over this process or over all workers (as in FitLoop).
  auto val_score = [&](const DataRef& d, const RowSet& r, const double* prm, const double* w) {
    if (comm == nullptr) return manifold->TotalScore(d, r, prm, w);
    double s[2];
    manifold->ScoreSums(d, r, prm, w, &s[0], &s[1]);
    comm->SumF64(s, 2);
    if (s[1] == 0.0) throw ZeroWeightError();
    return s[0] / s[1];
  };

  std::vector<double> val_params;
  double best_val_loss = kInf;
  if (val != nullptr) {
    val_params.resize(static_cast<size_t>(val->n * k));
    PredParam(*model, cfg.learning_rate, *val, 0, nt, val_params.data());
  }
  std::vector<intp> all_cols(static_cast<size_t>(p));
  for (intp j = 0; j < p; j++) all_cols[static_cast<size_t>(j)] = j;
  std::vector<double> w_batch;

  const intp first_itr = static_cast<intp>(model->iterations.size());
  watch.Lap(&out.t_setup);
  for (intp itr = first_itr; itr < cfg.n_estimators + first_itr; itr++) {
    // ---- the rows and columns of this iteration (NGBoost.sample) ----
    std::vector<intp> idxs;
    bool all_rows = true;
    if (cfg.minibatch_frac != 1.0) {
      intp sample_size = static_cast<intp>(cfg.minibatch_frac * static_cast<double>(n));
      if (sample_size > n)
        throw SampleError("Cannot take a larger sample than population when 'replace=False'");
      if (sample_size < 0) throw SampleError("Negative dimensions are not allowed");
      idxs = row_rng->ChoiceNoReplace(n, sample_size);
      all_rows = false;
    }
    std::vector<intp> col_idx;
    if (cfg.col_sample != 1.0) {
      intp col_size = 0;
      if (cfg.col_sample > 0.0) {
        col_size = static_cast<intp>(cfg.col_sample * static_cast<double>(p));
        if (col_size < 1) col_size = 1;
      }
      if (col_size > p)
        throw SampleError("Cannot take a larger sample than population when 'replace=False'");
      col_idx = rng->ChoiceNoReplace(p, col_size);
    } else {
      col_idx = all_cols;
    }
    const intp nb = all_rows ? n : static_cast<intp>(idxs.size());
    const intp n_cols = static_cast<intp>(col_idx.size());
    context->device->SetBatch(static_cast<std::uint64_t>(itr), all_rows ? nullptr : idxs.data(), nb,
                              col_idx.data(), n_cols);
    context->batch_id = static_cast<std::uint64_t>(itr);

    // The weights of the batch: only their sum is needed on the host.
    const double* wb = nullptr;
    if (sample_weight != nullptr) {
      if (all_rows) {
        wb = sample_weight;
      } else {
        w_batch.resize(static_cast<size_t>(nb));
        for (intp i = 0; i < nb; i++) w_batch[static_cast<size_t>(i)] = sample_weight[idxs[static_cast<size_t>(i)]];
        wb = w_batch.data();
      }
    }
    const double weight_sum =
        wb == nullptr ? static_cast<double>(nb) : (nb > 0 ? NpSum(wb, nb) : 0.0);  // np.sum(weights)
    // Weighted mean score of the batch at (parameters - scale * projection),
    // over this process or over all workers.
    auto total_score = [&](double scale) {
      double s[2] = {trainer->ScoreSum(scale), weight_sum};
      if (comm != nullptr) comm->SumF64(s, 2);
      if (s[1] == 0.0) throw ZeroWeightError();
      return s[0] / s[1];
    };
    auto mean_row_norm = [&](int which) {
      double s[2] = {trainer->RowNormSum(which), static_cast<double>(nb)};
      if (comm != nullptr) comm->SumF64(s, 2);
      return s[0] / s[1];
    };

    // ---- loss and gradient ----
    const double loss = total_score(0.0);
    out.loss_list.push_back(loss);
    watch.Lap(&out.t_loss);
    double not_finite = trainer->Gradients(cfg.natural_gradient) ? 0.0 : 1.0;
    if (comm != nullptr) comm->MaxF64(&not_finite, 1);
    if (not_finite != 0.0) {
      out.status = FitOutput::kNonFiniteGradient;
      out.status_itr = itr;
      out.failed_col_idx = col_idx;
      return out;
    }
    watch.Lap(&out.t_grad);

    // ---- one tree per parameter, grown from the device's histograms ----
    IterationRecord rec;
    rec.learners.resize(static_cast<size_t>(k));
    rec.seeds.assign(static_cast<size_t>(k), -1);
    // one seed per tree that draws random numbers, in the order of FitLoop
    for (intp j = 0; j < k; j++)
      if (HistTreeNeedsSeed(specs[static_cast<size_t>(j)])) rec.seeds[static_cast<size_t>(j)] = rng->RandInt(0, 2147483647);
    for (intp j = 0; j < k; j++) {
      const ExactTreeSpec& spec = specs[static_cast<size_t>(j)];
      ExactTreeParams resolved = ResolveExactTreeParams(spec, nb, wb);
      if (comm != nullptr) {
        // fractions of the sample count / weight refer to all workers' rows
        std::int64_t n_all = nb;
        comm->SumI64(&n_all, 1);
        double w_all = weight_sum;
        comm->SumF64(&w_all, 1);
        ExactTreeParams global = ResolveExactTreeParams(spec, static_cast<intp>(n_all), nullptr);
        global.min_weight_leaf = spec.min_weight_fraction_leaf * w_all;
        resolved = global;
      }
      std::vector<std::int8_t> monotonic;
      const HistTreeParams params = MakeHistTreeParams(spec, resolved, col_idx.data(), n_cols, p,
                                                       rec.seeds[static_cast<size_t>(j)], &monotonic);
      std::unique_ptr<HistSession> session = trainer->TreeSession(j);
      Tree session_tree;
      Tree tree = BuildHistTreeOnDevice(binned, session.get(), nb, col_idx.data(), n_cols, params, nt, comm,
                                        &session_tree);
      // (the device places the values by its own numbering of the nodes)
      trainer->SetProjection(j, session_tree.nodes.empty() ? tree : session_tree);
      rec.learners[static_cast<size_t>(j)] =
          std::make_unique<FittedHistTree>(std::move(tree), std::vector<std::int32_t>());
    }
    watch.Lap(&out.t_trees);

    // ---- line search (NGBoost.line_search) ----
    const double base_norm = mean_row_norm(1);
    LineSearchResult ls{1.0, 1};
    while (true) {
      const double trial = total_score(ls.scale);
      if (!std::isfinite(trial) || trial > loss || ls.scale > 256) break;
      ls.scale = ls.scale * 2;
    }
    while (true) {
      const double trial = total_score(ls.scale);
      if (ls.scale * base_norm < cfg.tol) break;
      if (std::isfinite(trial) && trial < loss) break;
      ls.scale = ls.scale * 0.5;
      ls.is_int = 0;
    }
    if (comm != nullptr) comm->Broadcast(&ls, sizeof(ls));  // rank 0 decides
    const double scale = ls.scale;
    rec.scale = scale;
    rec.scale_is_int = ls.is_int != 0;
    rec.col_idx = col_idx;
    watch.Lap(&out.t_line_search);

    // ---- params -= learning_rate * scale * predictions on all rows ----
    const double step = cfg.learning_rate * scale;
    trainer->Step(step);

    model->iterations.push_back(std::move(rec));
    const IterationRecord& done = model->iterations.back();

    double val_loss = 0.0;
    bool stop = false;
    if (val != nullptr) {
      const intp nv = val->n;
      std::vector<double> vpred(static_cast<size_t>(nv));
      for (intp j = 0; j < k; j++) {
        done.learners[static_cast<size_t>(j)]->PredictAll(*val, col_idx.data(), n_cols, nt, vpred.data());
        for (intp i = 0; i < nv; i++) val_params[static_cast<size_t>(i * k + j)] -= step * vpred[static_cast<size_t>(i)];
      }
      RowSet vrows;
      vrows.n = nv;
      val_loss = val_score(*val, vrows, val_params.data(), val_weight);
      out.val_loss_list.push_back(val_loss);
      if (val_loss < best_val_loss) {
        best_val_loss = val_loss;
        out.has_best = true;
        out.best_val_loss_itr = itr;
        out.best_val_loss = val_loss;
      }
      if (cfg.use_early_stopping &&
          static_cast<intp>(out.val_loss_list.size()) > cfg.early_stopping_rounds &&
          best_val_loss < MinOfTail(out.val_loss_list, cfg.early_stopping_rounds)) {
        if (cfg.verbose && hooks.on_message) hooks.on_message(0, out.best_val_loss_itr, best_val_loss);
        stop = true;
      }
    }

    watch.Lap(&out.t_update);
    if (stop) break;

    if (cfg.verbose && cfg.verbose_eval > 0 && itr % cfg.verbose_eval == 0 && hooks.on_verbose) {
      hooks.on_verbose(itr, loss, val_loss, scale, mean_row_norm(0) * scale);
    }
    if (base_norm < cfg.tol) {
      if (cfg.verbose && hooks.on_message) hooks.on_message(1, itr, 0.0);
      break;
    }
    if (hooks.on_iteration_end) hooks.on_iteration_end();
  }
  return out;
}

}  // namespace ngb
