/* cc quickstart.c -lngboost -lm */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "ngboost.h"

#define N 1000
#define P 3

static void check(int code) {
  if (code != NGB_OK) {
    fprintf(stderr, "error %d: %s\n", code, ngb_last_error());
    exit(1);
  }
}

int main(void) {
  static double x[N * P], y[N], params[N * 2], mean[N], level[N], upper[N];
  ngb_rng* rng;
  ngb_options* options;
  ngb_dataset* data;
  ngb_model* model;
  ngb_dist* dist;
  int i, covered = 0;

  check(ngb_rng_new(1, &rng));
  for (i = 0; i < N * P; i++) x[i] = ngb_rng_normal(rng, 0, 1);
  /* the noise grows with the second feature */
  for (i = 0; i < N; i++) y[i] = 2 * x[i * P] + exp(0.5 * x[i * P + 1]) * ngb_rng_normal(rng, 0, 1);

  check(ngb_dataset_dense(x, N, P, &data));
  check(ngb_dataset_set_target(data, y, N, 1));
  check(ngb_options_new(&options));
  check(ngb_options_set(options, "distribution", "Normal"));
  check(ngb_options_set(options, "n_estimators", "150"));
  check(ngb_options_set(options, "learning_rate", "0.05"));
  check(ngb_train(options, data, NULL, NULL, NULL, NULL, &model));

  check(ngb_model_predict(model, data, -1, mean)); /* -1: all iterations */
  check(ngb_model_predict_params(model, data, -1, params));
  check(ngb_model_dist(model, &dist));
  for (i = 0; i < N; i++) level[i] = 0.9;
  check(ngb_dist_quantile(dist, params, level, N, upper));
  for (i = 0; i < N; i++) covered += y[i] <= upper[i];
  printf("libngboost %s: y[0] = %.2f, predicted %.2f; %.1f%% of the targets are below their 90%% quantile\n",
         ngb_version(), y[0], mean[0], 100.0 * covered / N);

  ngb_dist_free(dist);
  ngb_model_free(model);
  ngb_dataset_free(data);
  ngb_options_free(options);
  ngb_rng_free(rng);
  return covered > 0.85 * N && covered < 0.97 * N ? 0 : 1;
}
