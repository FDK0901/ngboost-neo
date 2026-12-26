//! The C interface, as declared in `include/ngboost.h`, which documents it.
#![allow(non_camel_case_types, missing_docs)]
use std::os::raw::{c_char, c_int, c_void};

macro_rules! opaque {
    ($($name:ident),*) => { $(
        #[repr(C)]
        pub struct $name { _private: [u8; 0], _not_send: std::marker::PhantomData<*mut u8> }
    )* };
}
opaque!(
    ngb_rng,
    ngb_dataset,
    ngb_options,
    ngb_model,
    ngb_dist,
    ngb_tracker
);

#[repr(C)]
pub struct ngb_targets {
    pub y: *const f64,
    pub y_dim: i64,
    pub event: *const u8,
}

pub type RowsFn = unsafe extern "C" fn(*mut c_void, *const f64, i64, *mut f64) -> c_int;
pub type ScoreFn =
    unsafe extern "C" fn(*mut c_void, *const f64, *const ngb_targets, i64, *mut f64) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ngb_distribution {
    pub user: *mut c_void,
    pub n_params: i64,
    pub fit: Option<unsafe extern "C" fn(*mut c_void, *const ngb_targets, i64, *mut f64) -> c_int>,
    pub score: Option<ScoreFn>,
    pub d_score: Option<ScoreFn>,
    pub metric: Option<RowsFn>,
    pub sample:
        Option<unsafe extern "C" fn(*mut c_void, *const f64, i64, *mut ngb_rng, *mut f64) -> c_int>,
    pub mean: Option<RowsFn>,
}

pub type WriteFn = unsafe extern "C" fn(*mut c_void, *const c_void, i64);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ngb_learner {
    pub user: *mut c_void,
    #[allow(clippy::type_complexity)]
    pub fit: Option<
        unsafe extern "C" fn(
            *mut c_void,
            i64,
            *const *const f32,
            i64,
            i64,
            *const f64,
            *const f64,
            u32,
            *mut *mut c_void,
        ) -> c_int,
    >,
    pub predict: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *const c_void,
            *const *const f32,
            i64,
            i64,
            *mut f64,
        ) -> c_int,
    >,
    pub free_fitted: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    pub save:
        Option<unsafe extern "C" fn(*mut c_void, *const c_void, WriteFn, *mut c_void) -> c_int>,
    pub load:
        Option<unsafe extern "C" fn(*mut c_void, *const c_void, i64, *mut *mut c_void) -> c_int>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ngb_callbacks {
    pub user: *mut c_void,
    pub on_iteration: Option<unsafe extern "C" fn(*mut c_void, i64, f64, f64) -> c_int>,
    pub log: Option<unsafe extern "C" fn(*mut c_void, *const c_char)>,
}

extern "C" {
    pub fn ngb_last_error() -> *const c_char;
    pub fn ngb_version() -> *const c_char;
    pub fn ngb_device_available(device: *const c_char) -> c_int;
    pub fn ngb_use_blas(library_path: *const c_char) -> c_int;

    pub fn ngb_rng_new(seed: u32, out: *mut *mut ngb_rng) -> c_int;
    pub fn ngb_rng_free(rng: *mut ngb_rng);
    pub fn ngb_rng_uniform(rng: *mut ngb_rng) -> f64;
    pub fn ngb_rng_normal(rng: *mut ngb_rng, mean: f64, sd: f64) -> f64;
    pub fn ngb_rng_gamma(rng: *mut ngb_rng, shape: f64, scale: f64) -> f64;
    pub fn ngb_rng_beta(rng: *mut ngb_rng, a: f64, b: f64) -> f64;
    pub fn ngb_rng_binomial(rng: *mut ngb_rng, n: i64, p: f64) -> i64;
    pub fn ngb_rng_poisson(rng: *mut ngb_rng, mean: f64) -> i64;

    pub fn ngb_dataset_dense(x: *const f64, n: i64, p: i64, out: *mut *mut ngb_dataset) -> c_int;
    pub fn ngb_dataset_dense_f32(
        x: *const f32,
        n: i64,
        p: i64,
        out: *mut *mut ngb_dataset,
    ) -> c_int;
    pub fn ngb_dataset_csr(
        indptr: *const i64,
        indices: *const i64,
        values: *const f64,
        n: i64,
        p: i64,
        out: *mut *mut ngb_dataset,
    ) -> c_int;
    pub fn ngb_dataset_set_target(d: *mut ngb_dataset, y: *const f64, n: i64, y_dim: i64) -> c_int;
    pub fn ngb_dataset_set_target_f32(
        d: *mut ngb_dataset,
        y: *const f32,
        n: i64,
        y_dim: i64,
    ) -> c_int;
    pub fn ngb_dataset_set_event(d: *mut ngb_dataset, event: *const u8, n: i64) -> c_int;
    pub fn ngb_dataset_set_weight(d: *mut ngb_dataset, weight: *const f64, n: i64) -> c_int;
    pub fn ngb_dataset_rows(d: *const ngb_dataset) -> i64;
    pub fn ngb_dataset_features(d: *const ngb_dataset) -> i64;
    pub fn ngb_dataset_target_dim(d: *const ngb_dataset) -> i64;
    pub fn ngb_dataset_free(d: *mut ngb_dataset);

    pub fn ngb_options_new(out: *mut *mut ngb_options) -> c_int;
    pub fn ngb_options_set(o: *mut ngb_options, key: *const c_char, value: *const c_char) -> c_int;
    pub fn ngb_options_free(o: *mut ngb_options);

    pub fn ngb_train(
        options: *const ngb_options,
        train: *const ngb_dataset,
        val: *const ngb_dataset,
        dist: *const ngb_distribution,
        learner: *const ngb_learner,
        callbacks: *const ngb_callbacks,
        out: *mut *mut ngb_model,
    ) -> c_int;
    pub fn ngb_model_continue(
        m: *mut ngb_model,
        n_estimators: i64,
        train: *const ngb_dataset,
        val: *const ngb_dataset,
        callbacks: *const ngb_callbacks,
    ) -> c_int;
    pub fn ngb_model_free(m: *mut ngb_model);
    pub fn ngb_model_n_params(m: *const ngb_model) -> i64;
    pub fn ngb_model_n_features(m: *const ngb_model) -> i64;
    pub fn ngb_model_n_iterations(m: *const ngb_model) -> i64;
    pub fn ngb_model_target_dim(m: *const ngb_model) -> i64;
    pub fn ngb_model_n_classes(m: *const ngb_model) -> i64;
    pub fn ngb_model_best_iteration(m: *const ngb_model) -> i64;
    pub fn ngb_model_on_device(m: *const ngb_model) -> c_int;
    pub fn ngb_model_train_loss(m: *const ngb_model, out: *mut f64, capacity: i64) -> i64;
    pub fn ngb_model_val_loss(m: *const ngb_model, out: *mut f64, capacity: i64) -> i64;
    pub fn ngb_model_init_params(m: *const ngb_model, out: *mut f64) -> c_int;
    pub fn ngb_model_predict_params(
        m: *const ngb_model,
        d: *const ngb_dataset,
        max_iter: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_model_predict(
        m: *const ngb_model,
        d: *const ngb_dataset,
        max_iter: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_model_predict_proba(
        m: *const ngb_model,
        d: *const ngb_dataset,
        max_iter: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_model_score(
        m: *const ngb_model,
        d: *const ngb_dataset,
        max_iter: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_model_feature_importances(m: *const ngb_model, out: *mut f64) -> c_int;
    pub fn ngb_model_save(m: *const ngb_model, path: *const c_char) -> c_int;
    pub fn ngb_model_load(
        path: *const c_char,
        dist: *const ngb_distribution,
        learner: *const ngb_learner,
        out: *mut *mut ngb_model,
    ) -> c_int;
    pub fn ngb_model_to_bytes(
        m: *const ngb_model,
        out: *mut c_void,
        capacity: i64,
        size: *mut i64,
    ) -> c_int;
    pub fn ngb_model_from_bytes(
        bytes: *const c_void,
        size: i64,
        dist: *const ngb_distribution,
        learner: *const ngb_learner,
        out: *mut *mut ngb_model,
    ) -> c_int;

    pub fn ngb_tracker_start(
        n_workers: i64,
        port: c_int,
        timeout_seconds: c_int,
        out: *mut *mut ngb_tracker,
    ) -> c_int;
    pub fn ngb_tracker_port(t: *const ngb_tracker) -> c_int;
    pub fn ngb_tracker_wait(t: *mut ngb_tracker) -> c_int;
    pub fn ngb_tracker_free(t: *mut ngb_tracker);

    pub fn ngb_distribution_names() -> *const c_char;
    pub fn ngb_dist_new(options: *const ngb_options, out: *mut *mut ngb_dist) -> c_int;
    pub fn ngb_model_dist(m: *const ngb_model, out: *mut *mut ngb_dist) -> c_int;
    pub fn ngb_dist_free(d: *mut ngb_dist);
    pub fn ngb_dist_n_params(d: *const ngb_dist) -> i64;
    pub fn ngb_dist_n_classes(d: *const ngb_dist) -> i64;
    pub fn ngb_dist_target_dim(d: *const ngb_dist) -> i64;
    pub fn ngb_dist_fit(d: *const ngb_dist, y: *const f64, n: i64, params: *mut f64) -> c_int;
    pub fn ngb_dist_score(
        d: *const ngb_dist,
        params: *const f64,
        y: *const f64,
        event: *const u8,
        n: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_dist_d_score(
        d: *const ngb_dist,
        params: *const f64,
        y: *const f64,
        event: *const u8,
        n: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_dist_metric(
        d: *const ngb_dist,
        params: *const f64,
        n: i64,
        rng: *mut ngb_rng,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_dist_mean(d: *const ngb_dist, params: *const f64, n: i64, out: *mut f64) -> c_int;
    pub fn ngb_dist_proba(d: *const ngb_dist, params: *const f64, n: i64, out: *mut f64) -> c_int;
    pub fn ngb_dist_cdf(
        d: *const ngb_dist,
        params: *const f64,
        y: *const f64,
        n: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_dist_quantile(
        d: *const ngb_dist,
        params: *const f64,
        q: *const f64,
        n: i64,
        out: *mut f64,
    ) -> c_int;
    pub fn ngb_dist_sample(
        d: *const ngb_dist,
        params: *const f64,
        n: i64,
        rng: *mut ngb_rng,
        out: *mut f64,
    ) -> c_int;
}
