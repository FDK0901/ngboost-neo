/* libngboost: natural gradient boosting for probabilistic prediction, callable
 * from C, and through it from C++ (ngboost.hpp), Rust (rust/) and others. It
 * needs no Python.
 *
 * Conventions
 *  - Functions return NGB_OK or an error code; ngb_last_error() then describes
 *    the error of the calling thread. No C++ exception leaves the library.
 *  - Matrices are row-major. Counts are int64_t. NaN in dense features means
 *    "missing"; infinities are refused.
 *  - Objects are created by a function with an `out` argument and released by the
 *    matching _free function (which accepts NULL).
 *  - A dataset or a model may be read by several threads at once; changing one
 *    needs exclusive access.
 *  - The parameters of a distribution are the internal ones the model boosts, such
 *    as (mean, log standard deviation) for Normal; docs/libngboost.md lists them.
 */
#ifndef NGBOOST_H_
#define NGBOOST_H_

#include <stdint.h>

#if defined(NGB_STATIC)
#define NGB_API
#elif defined(__GNUC__)
#define NGB_API __attribute__((visibility("default")))
#else
#define NGB_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
  NGB_OK = 0,
  NGB_INVALID = 1,  /* an argument, an option or the data */
  NGB_RUNTIME = 2,  /* anything that went wrong while computing */
  NGB_CALLBACK = 3, /* a user callback reported an error */
  NGB_DIVERGED = 4, /* the gradient became non-finite; try a lower learning_rate */
  NGB_IO = 5        /* a file, or bytes that are not a model */
};

NGB_API const char* ngb_last_error(void);
NGB_API const char* ngb_version(void);
/* 1 if a device ("cpu", "cuda:0", "rocm", "mlx", ...) can be used, else 0 with the
 * reason in ngb_last_error(). */
NGB_API int ngb_device_available(const char* device);
/* Take LAPACK and BLAS from this library (an OpenBLAS), for instance the one inside
 * NumPy's wheel, to get the last bits of the Python package's exact mode on
 * Linux. Without it a built-in implementation is used. macOS always uses
 * Accelerate. Call it before anything else. */
NGB_API int ngb_use_blas(const char* library_path);

/* ---- random numbers (NumPy's legacy RandomState) --------------------------- */

typedef struct ngb_rng ngb_rng;
NGB_API int ngb_rng_new(uint32_t seed, ngb_rng** out);
NGB_API void ngb_rng_free(ngb_rng* rng);
NGB_API double ngb_rng_uniform(ngb_rng* rng);
NGB_API double ngb_rng_normal(ngb_rng* rng, double mean, double sd);
NGB_API double ngb_rng_gamma(ngb_rng* rng, double shape, double scale);
NGB_API double ngb_rng_beta(ngb_rng* rng, double a, double b);
NGB_API int64_t ngb_rng_binomial(ngb_rng* rng, int64_t n, double p);
NGB_API int64_t ngb_rng_poisson(ngb_rng* rng, double mean);

/* ---- data ------------------------------------------------------------------ */

typedef struct ngb_dataset ngb_dataset;
NGB_API int ngb_dataset_dense(const double* x, int64_t n_rows, int64_t n_features, ngb_dataset** out);
NGB_API int ngb_dataset_dense_f32(const float* x, int64_t n_rows, int64_t n_features, ngb_dataset** out);
/* Compressed sparse rows: indptr has n_rows + 1 entries. */
NGB_API int ngb_dataset_csr(const int64_t* indptr, const int64_t* indices, const double* values, int64_t n_rows,
                            int64_t n_features, ngb_dataset** out);
/* n_rows x y_dim values (y_dim is 1 except for multivariate distributions). For
 * classification the values are class numbers 0, 1, ... */
NGB_API int ngb_dataset_set_target(ngb_dataset* data, const double* y, int64_t n_rows, int64_t y_dim);
NGB_API int ngb_dataset_set_target_f32(ngb_dataset* data, const float* y, int64_t n_rows, int64_t y_dim);
/* Survival data: 1 where the event was observed, 0 where the row is right-censored. */
NGB_API int ngb_dataset_set_event(ngb_dataset* data, const uint8_t* event, int64_t n_rows);
NGB_API int ngb_dataset_set_weight(ngb_dataset* data, const double* weight, int64_t n_rows);
NGB_API int64_t ngb_dataset_rows(const ngb_dataset* data);
NGB_API int64_t ngb_dataset_features(const ngb_dataset* data);
/* The y_dim of the targets, 0 while there are none. */
NGB_API int64_t ngb_dataset_target_dim(const ngb_dataset* data);
NGB_API void ngb_dataset_free(ngb_dataset* data);

/* ---- options ---------------------------------------------------------------- */

/* Set by name, values as text ("0.05", "true", "none", "1,0,-1"):
 *   distribution        a name of ngb_distribution_names()           Normal
 *   score               LogScore | CRPScore                          LogScore
 *   size                classes, trials or dimensions; 0: from the targets (trials: 1)   0
 *   fixed_df, max_df, init_df   constants of the Student t classes   3, 1000, 3
 *   n_estimators 500, learning_rate 0.01, minibatch_frac 1, col_sample 1, tol 1e-4,
 *   natural_gradient true, random_state 0, sampling_seed 0 (the samples of a sampled metric:
 *                       exact trees only, histogram mode takes those metrics exactly)
 *   early_stopping_rounds none, validation_fraction 0.1 (used when no validation set is given)
 *   n_threads 0 (all), tree_method auto | exact | hist, device cpu, max_bin 256
 *   verbose false, verbose_eval 100
 *   init_params         start from these values instead of a fit to the targets
 *   n_workers, worker_rank, tracker_host, tracker_port   one worker of a distributed fit (see below)
 *   and those of scikit-learn's DecisionTreeRegressor: max_depth 3, criterion
 *   squared_error | absolute_error | poisson, splitter best | random,
 *   max_features (none, a count, a fraction with a point, sqrt, log2),
 *   max_leaf_nodes, min_samples_split, min_samples_leaf (counts, or fractions with
 *   a point), min_weight_fraction_leaf, min_impurity_decrease, ccp_alpha,
 *   monotonic_cst, tree_random_state, and categorical_features (column numbers:
 *   their values are category labels, any numbers). tree_method=hist takes all of
 *   them but criterion and categorical_features, and trees of at most 12 levels. */
typedef struct ngb_options ngb_options;
NGB_API int ngb_options_new(ngb_options** out);
NGB_API int ngb_options_set(ngb_options* options, const char* key, const char* value);
NGB_API void ngb_options_free(ngb_options* options);

/* ---- custom distributions, scores and base learners ------------------------- */

typedef struct ngb_targets {
  const double* y;      /* n_rows x y_dim */
  int64_t y_dim;
  const uint8_t* event; /* NULL when nothing is censored */
} ngb_targets;

/* A distribution together with a proper scoring rule. The functions get all rows
 * at once, are never called by two threads at a time, and return 0, or anything
 * else to abort the fit. `params` is n_rows x n_params. */
typedef struct ngb_distribution {
  void* user;
  int64_t n_params;
  /* The parameters that describe the targets without features (n_params values). */
  int (*fit)(void* user, const ngb_targets* t, int64_t n_rows, double* params);
  /* The score of each row (lower is better), such as -log density. */
  int (*score)(void* user, const double* params, const ngb_targets* t, int64_t n_rows, double* out);
  /* Its gradient by the parameters, n_rows x n_params. */
  int (*d_score)(void* user, const double* params, const ngb_targets* t, int64_t n_rows, double* out);
  /* The metric of the natural gradient, n_rows x n_params x n_params. NULL: the
   * average over 100 samples of d_score's outer products, which needs `sample`
   * and is right for log scores. */
  int (*metric)(void* user, const double* params, int64_t n_rows, double* out);
  /* One draw per row, n_rows x y_dim. May be NULL. */
  int (*sample)(void* user, const double* params, int64_t n_rows, ngb_rng* rng, double* out);
  /* The mean of each row, n_rows x y_dim. May be NULL. */
  int (*mean)(void* user, const double* params, int64_t n_rows, double* out);
} ngb_distribution;

/* A regression method to boost instead of trees. `x` has one pointer per feature,
 * to n_rows values each (NaN: missing). */
typedef struct ngb_learner {
  void* user;
  /* Fit `target` (weights may be NULL) and store the fitted object in *fitted.
   * `parameter` is the distribution parameter it is for, `seed` a random seed. */
  int (*fit)(void* user, int64_t parameter, const float* const* x, int64_t n_rows, int64_t n_features,
             const double* target, const double* weight, uint32_t seed, void** fitted);
  int (*predict)(void* user, const void* fitted, const float* const* x, int64_t n_rows, int64_t n_features,
                 double* out);
  void (*free_fitted)(void* user, void* fitted);
  /* To save and load models; may be NULL. `save` calls write(context, bytes, size)
   * any number of times. */
  int (*save)(void* user, const void* fitted, void (*write)(void* context, const void* bytes, int64_t size),
              void* context);
  int (*load)(void* user, const void* bytes, int64_t size, void** fitted);
} ngb_learner;

typedef struct ngb_callbacks {
  void* user;
  /* After every iteration; val_loss is NaN without validation data. Return 0 to go
   * on, 1 to stop and keep the model, anything else to abort. May be NULL. */
  int (*on_iteration)(void* user, int64_t iteration, double train_loss, double val_loss);
  /* Progress lines (option "verbose"); NULL: standard error. */
  void (*log)(void* user, const char* line);
} ngb_callbacks;

/* ---- models ------------------------------------------------------------------- */

typedef struct ngb_model ngb_model;
/* `val`, `dist`, `learner` and `callbacks` may be NULL. `dist` replaces the
 * options "distribution" and "score", `learner` the trees; both structs are copied,
 * and what `user` points to has to outlive the model. If the fit is aborted or
 * diverges, *out is still set, to a model with the iterations finished so far;
 * after any other error it is NULL. */
NGB_API int ngb_train(const ngb_options* options, const ngb_dataset* train, const ngb_dataset* val,
                      const ngb_distribution* dist, const ngb_learner* learner, const ngb_callbacks* callbacks,
                      ngb_model** out);
/* n_estimators more iterations. */
NGB_API int ngb_model_continue(ngb_model* model, int64_t n_estimators, const ngb_dataset* train,
                               const ngb_dataset* val, const ngb_callbacks* callbacks);
NGB_API void ngb_model_free(ngb_model* model);

NGB_API int64_t ngb_model_n_params(const ngb_model* model);
NGB_API int64_t ngb_model_n_features(const ngb_model* model);
NGB_API int64_t ngb_model_n_iterations(const ngb_model* model);
/* Values per row of mean(): the dimensions of the target. */
NGB_API int64_t ngb_model_target_dim(const ngb_model* model);
/* The number of classes, or 0 for regression. */
NGB_API int64_t ngb_model_n_classes(const ngb_model* model);
/* The iteration with the lowest validation loss, or -1. */
NGB_API int64_t ngb_model_best_iteration(const ngb_model* model);
/* Whether the last fit ran entirely on the device. */
NGB_API int ngb_model_on_device(const ngb_model* model);
/* Losses per iteration of the last fit. Returns their number; copies at most `capacity`. */
NGB_API int64_t ngb_model_train_loss(const ngb_model* model, double* out, int64_t capacity);
NGB_API int64_t ngb_model_val_loss(const ngb_model* model, double* out, int64_t capacity);
/* n_params values: the parameters before the first iteration. */
NGB_API int ngb_model_init_params(const ngb_model* model, double* out);

/* max_iter: how many boosting iterations to use, as the reference's max_iter: 0 gives the
 * starting distribution; a negative number, or one beyond the model's iterations, all of them. */
NGB_API int ngb_model_predict_params(const ngb_model* model, const ngb_dataset* data, int64_t max_iter, double* out);
/* The mean (n_rows x target_dim), or the most likely class. */
NGB_API int ngb_model_predict(const ngb_model* model, const ngb_dataset* data, int64_t max_iter, double* out);
/* n_rows x classes; classification only. */
NGB_API int ngb_model_predict_proba(const ngb_model* model, const ngb_dataset* data, int64_t max_iter, double* out);
/* The (weighted) mean score of data with targets; lower is better. */
NGB_API int ngb_model_score(const ngb_model* model, const ngb_dataset* data, int64_t max_iter, double* out);
/* n_params x n_features. */
NGB_API int ngb_model_feature_importances(const ngb_model* model, double* out);

NGB_API int ngb_model_save(const ngb_model* model, const char* path);
/* `dist` / `learner`: required when the model was trained with them. */
NGB_API int ngb_model_load(const char* path, const ngb_distribution* dist, const ngb_learner* learner,
                           ngb_model** out);
/* The same in memory: returns the size in *size and copies when it fits. */
NGB_API int ngb_model_to_bytes(const ngb_model* model, void* out, int64_t capacity, int64_t* size);
NGB_API int ngb_model_from_bytes(const void* bytes, int64_t size, const ngb_distribution* dist,
                                 const ngb_learner* learner, ngb_model** out);

/* ---- distributed training ------------------------------------------------------- */

/* Several processes, on one machine or on many, each with a share of the rows
 * (and its own GPU, if any), build one model together:
 *   1. one of them, or a process of its own, starts a tracker for N workers;
 *   2. each worker calls ngb_train on its rows with the options n_workers=N,
 *      worker_rank (0 ... N-1, all different), tracker_host and tracker_port;
 *   3. every worker returns the same model.
 * The tracker only introduces the workers to each other; the data moves between
 * the workers. The options of worker 0 are used by all (except n_threads, device
 * and verbose, which are each worker's own). Trees are histogram trees. With
 * minibatch_frac=1 the model is the one a single process builds with
 * tree_method=hist from the same rows. Custom distributions work if every worker
 * is given the same one; custom base learners do not. The targets pass through
 * the workers once, for the starting fit, unless init_params is set. */
typedef struct ngb_tracker ngb_tracker;
/* Listens on all interfaces on `port` (0: any free one). The workers have
 * `timeout_seconds` to show up (0: ten minutes). */
NGB_API int ngb_tracker_start(int64_t n_workers, int port, int timeout_seconds, ngb_tracker** out);
NGB_API int ngb_tracker_port(const ngb_tracker* tracker);
/* Waits until all workers have finished; an error if one of them failed or did
 * not show up. */
NGB_API int ngb_tracker_wait(ngb_tracker* tracker);
/* Ends the session, if it is still running. */
NGB_API void ngb_tracker_free(ngb_tracker* tracker);

/* ---- built-in distributions --------------------------------------------------- */

typedef struct ngb_dist ngb_dist;
/* Comma-separated. */
NGB_API const char* ngb_distribution_names(void);
/* The options "distribution", "score", "size" and the *_df constants are read. */
NGB_API int ngb_dist_new(const ngb_options* options, ngb_dist** out);
/* The distribution of a model (an error for custom ones). */
NGB_API int ngb_model_dist(const ngb_model* model, ngb_dist** out);
NGB_API void ngb_dist_free(ngb_dist* dist);
NGB_API int64_t ngb_dist_n_params(const ngb_dist* dist);
NGB_API int64_t ngb_dist_n_classes(const ngb_dist* dist);
NGB_API int64_t ngb_dist_target_dim(const ngb_dist* dist);
/* n_params values: the starting fit. */
NGB_API int ngb_dist_fit(const ngb_dist* dist, const double* y, int64_t n_rows, double* params);
/* All of these take one row of parameters per row; `event` may be NULL. */
NGB_API int ngb_dist_score(const ngb_dist* dist, const double* params, const double* y, const uint8_t* event,
                           int64_t n_rows, double* out);
NGB_API int ngb_dist_d_score(const ngb_dist* dist, const double* params, const double* y, const uint8_t* event,
                             int64_t n_rows, double* out);
NGB_API int ngb_dist_metric(const ngb_dist* dist, const double* params, int64_t n_rows, ngb_rng* rng, double* out);
NGB_API int ngb_dist_mean(const ngb_dist* dist, const double* params, int64_t n_rows, double* out);
NGB_API int ngb_dist_proba(const ngb_dist* dist, const double* params, int64_t n_rows, double* out);
NGB_API int ngb_dist_cdf(const ngb_dist* dist, const double* params, const double* y, int64_t n_rows, double* out);
NGB_API int ngb_dist_quantile(const ngb_dist* dist, const double* params, const double* q, int64_t n_rows,
                              double* out);
NGB_API int ngb_dist_sample(const ngb_dist* dist, const double* params, int64_t n_rows, ngb_rng* rng, double* out);

#ifdef __cplusplus
}
#endif
#endif /* NGBOOST_H_ */
