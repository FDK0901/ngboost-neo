//! Distributions and base learners written in Rust, and their C tables.
use crate::{ffi, Rng};
use std::any::Any;
use std::os::raw::{c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// What a custom function may fail with.
pub type CustomError = Box<dyn std::error::Error + Send + Sync>;
/// The result of a custom function.
pub type CustomResult = Result<(), CustomError>;

/// The targets of a batch of rows.
#[derive(Clone, Copy, Debug)]
pub struct Targets<'a> {
    /// `n_rows * y_dim` values, row by row.
    pub y: &'a [f64],
    /// Values per row.
    pub y_dim: usize,
    /// 1 where the event was observed, 0 where the row is censored.
    pub event: Option<&'a [u8]>,
}

/// A distribution together with a proper scoring rule.
///
/// `params` holds [`n_params`](Self::n_params) values per row. The functions get
/// all rows of a batch at once and are never called concurrently.
pub trait Distribution: Send + Sync {
    /// Parameters per row.
    fn n_params(&self) -> usize;
    /// The parameters that describe the targets without any features.
    fn fit(&self, targets: Targets, params: &mut [f64]) -> CustomResult;
    /// The score of each row; lower is better (such as the negative log density).
    fn score(&self, params: &[f64], targets: Targets, out: &mut [f64]) -> CustomResult;
    /// Its gradient, `n_params` values per row.
    fn d_score(&self, params: &[f64], targets: Targets, out: &mut [f64]) -> CustomResult;
    /// Whether [`metric`](Self::metric) is provided. Otherwise the metric is
    /// averaged over sampled gradients, which needs [`sample`](Self::sample).
    fn has_metric(&self) -> bool {
        false
    }
    /// The metric of the natural gradient, `n_params * n_params` values per row.
    fn metric(&self, _params: &[f64], _out: &mut [f64]) -> CustomResult {
        Err("metric is not provided".into())
    }
    /// Whether [`sample`](Self::sample) is provided.
    fn has_sample(&self) -> bool {
        false
    }
    /// One draw per row, `y_dim` values each.
    fn sample(&self, _params: &[f64], _rng: &mut Rng, _out: &mut [f64]) -> CustomResult {
        Err("sample is not provided".into())
    }
    /// The mean of each row, `y_dim` values each, which `Model::predict` returns.
    fn mean(&self, _params: &[f64], _out: &mut [f64]) -> CustomResult {
        Err("mean is not provided".into())
    }
}

/// The features of a batch, by column; NaN means missing.
#[derive(Clone, Copy)]
pub struct Columns<'a> {
    columns: &'a [*const f32],
    n_rows: usize,
}

impl<'a> Columns<'a> {
    /// The number of rows.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }
    /// The number of features.
    pub fn n_features(&self) -> usize {
        self.columns.len()
    }
    /// The values of feature `j`.
    pub fn column(&self, j: usize) -> &'a [f32] {
        // SAFETY: the library passes one valid pointer to n_rows values per feature.
        unsafe { slice(self.columns[j], self.n_rows) }
    }
}

/// A fitted base learner.
pub trait FittedLearner: Send + Sync {
    /// One prediction per row.
    fn predict(&self, x: Columns, out: &mut [f64]) -> CustomResult;
    /// The learner as bytes, for saving models.
    fn save(&self) -> Result<Vec<u8>, CustomError> {
        Err("this learner cannot be saved".into())
    }
}

/// A regression method to boost instead of trees.
pub trait Learner: Send + Sync {
    /// Fits `target`, the gradient by distribution parameter number `parameter`.
    fn fit(
        &self,
        parameter: usize,
        x: Columns,
        target: &[f64],
        weight: Option<&[f64]>,
        seed: u32,
    ) -> Result<Box<dyn FittedLearner>, CustomError>;
    /// The inverse of [`FittedLearner::save`].
    fn load(&self, _bytes: &[u8]) -> Result<Box<dyn FittedLearner>, CustomError> {
        Err("this learner cannot be loaded".into())
    }
}

/// SAFETY: `p` points to `n` values, or `n` is 0.
unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}
/// SAFETY: as `slice`, and nothing else refers to the values.
unsafe fn slice_mut<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    if n == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(p, n)
    }
}

pub(crate) enum Raised {
    Error(CustomError),
    Panic(Box<dyn Any + Send>),
}

/// The custom objects of a model, what `user` points to, and what they raised.
pub(crate) struct Custom {
    pub distribution: Option<Arc<dyn Distribution>>,
    pub learner: Option<Arc<dyn Learner>>,
    /// Values per row of the targets.
    pub y_dim: AtomicUsize,
    raised: Mutex<Option<Raised>>,
}

impl Custom {
    pub fn new(
        distribution: Option<Arc<dyn Distribution>>,
        learner: Option<Arc<dyn Learner>>,
        y_dim: usize,
    ) -> Box<Self> {
        Box::new(Custom {
            distribution,
            learner,
            y_dim: AtomicUsize::new(y_dim),
            raised: Mutex::new(None),
        })
    }
    /// Runs a callback; no panic crosses into C++.
    fn guard(&self, f: impl FnOnce() -> CustomResult) -> c_int {
        let raised = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(())) => return 0,
            Ok(Err(e)) => Raised::Error(e),
            Err(p) => Raised::Panic(p),
        };
        *self.raised.lock().unwrap_or_else(|e| e.into_inner()) = Some(raised);
        -1
    }
    pub fn take(&self) -> Option<Raised> {
        self.raised.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
    fn dist(&self) -> &dyn Distribution {
        self.distribution
            .as_deref()
            .expect("the table exists only with a distribution")
    }
    fn base(&self) -> &dyn Learner {
        self.learner
            .as_deref()
            .expect("the table exists only with a learner")
    }

    pub fn distribution_table(&self) -> Option<ffi::ngb_distribution> {
        let d = self.distribution.as_deref()?;
        Some(ffi::ngb_distribution {
            user: self as *const Custom as *mut c_void,
            n_params: d.n_params() as i64,
            fit: Some(dist_fit),
            score: Some(dist_score),
            d_score: Some(dist_d_score),
            metric: if d.has_metric() {
                Some(dist_metric)
            } else {
                None
            },
            sample: if d.has_sample() {
                Some(dist_sample)
            } else {
                None
            },
            mean: Some(dist_mean),
        })
    }
    pub fn learner_table(&self) -> Option<ffi::ngb_learner> {
        self.learner.as_ref()?;
        Some(ffi::ngb_learner {
            user: self as *const Custom as *mut c_void,
            fit: Some(learner_fit),
            predict: Some(learner_predict),
            free_fitted: Some(learner_free),
            save: Some(learner_save),
            load: Some(learner_load),
        })
    }
}

// SAFETY of the functions below: libngboost calls them with the `user` pointer of
// the table, which is a Custom that outlives the model, and with arrays of the
// sizes include/ngboost.h states.

unsafe fn custom<'a>(user: *mut c_void) -> &'a Custom {
    &*(user as *const Custom)
}
unsafe fn targets<'a>(t: *const ffi::ngb_targets, n: usize) -> Targets<'a> {
    let t = &*t;
    Targets {
        y: slice(t.y, n * t.y_dim as usize),
        y_dim: t.y_dim as usize,
        event: if t.event.is_null() {
            None
        } else {
            Some(slice(t.event, n))
        },
    }
}

unsafe extern "C" fn dist_fit(
    u: *mut c_void,
    t: *const ffi::ngb_targets,
    n: i64,
    params: *mut f64,
) -> c_int {
    let c = custom(u);
    c.guard(|| {
        c.dist().fit(
            targets(t, n as usize),
            slice_mut(params, c.dist().n_params()),
        )
    })
}
unsafe extern "C" fn dist_score(
    u: *mut c_void,
    p: *const f64,
    t: *const ffi::ngb_targets,
    n: i64,
    out: *mut f64,
) -> c_int {
    let (c, n) = (custom(u), n as usize);
    c.guard(|| {
        c.dist().score(
            slice(p, n * c.dist().n_params()),
            targets(t, n),
            slice_mut(out, n),
        )
    })
}
unsafe extern "C" fn dist_d_score(
    u: *mut c_void,
    p: *const f64,
    t: *const ffi::ngb_targets,
    n: i64,
    out: *mut f64,
) -> c_int {
    let (c, n) = (custom(u), n as usize);
    c.guard(|| {
        let k = c.dist().n_params();
        c.dist()
            .d_score(slice(p, n * k), targets(t, n), slice_mut(out, n * k))
    })
}
unsafe extern "C" fn dist_metric(u: *mut c_void, p: *const f64, n: i64, out: *mut f64) -> c_int {
    let (c, n) = (custom(u), n as usize);
    c.guard(|| {
        let k = c.dist().n_params();
        c.dist().metric(slice(p, n * k), slice_mut(out, n * k * k))
    })
}
unsafe extern "C" fn dist_sample(
    u: *mut c_void,
    p: *const f64,
    n: i64,
    rng: *mut ffi::ngb_rng,
    out: *mut f64,
) -> c_int {
    let (c, n) = (custom(u), n as usize);
    c.guard(|| {
        let mut rng = Rng::borrowed(rng);
        c.dist().sample(
            slice(p, n * c.dist().n_params()),
            &mut rng,
            slice_mut(out, n * c.y_dim.load(Ordering::Relaxed)),
        )
    })
}
unsafe extern "C" fn dist_mean(u: *mut c_void, p: *const f64, n: i64, out: *mut f64) -> c_int {
    let (c, n) = (custom(u), n as usize);
    c.guard(|| {
        c.dist().mean(
            slice(p, n * c.dist().n_params()),
            slice_mut(out, n * c.y_dim.load(Ordering::Relaxed)),
        )
    })
}

unsafe fn columns<'a>(x: *const *const f32, n: i64, p: i64) -> Columns<'a> {
    Columns {
        columns: slice(x, p as usize),
        n_rows: n as usize,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn learner_fit(
    u: *mut c_void,
    parameter: i64,
    x: *const *const f32,
    n: i64,
    p: i64,
    target: *const f64,
    weight: *const f64,
    seed: u32,
    out: *mut *mut c_void,
) -> c_int {
    let c = custom(u);
    c.guard(|| {
        let w = if weight.is_null() {
            None
        } else {
            Some(slice(weight, n as usize))
        };
        let fitted = c.base().fit(
            parameter as usize,
            columns(x, n, p),
            slice(target, n as usize),
            w,
            seed,
        )?;
        *out = Box::into_raw(Box::new(fitted)) as *mut c_void;
        Ok(())
    })
}
unsafe extern "C" fn learner_predict(
    u: *mut c_void,
    f: *const c_void,
    x: *const *const f32,
    n: i64,
    p: i64,
    out: *mut f64,
) -> c_int {
    let fitted = &*(f as *const Box<dyn FittedLearner>);
    custom(u).guard(|| fitted.predict(columns(x, n, p), slice_mut(out, n as usize)))
}
unsafe extern "C" fn learner_free(_: *mut c_void, f: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(Box::from_raw(f as *mut Box<dyn FittedLearner>))
    }));
}
unsafe extern "C" fn learner_save(
    u: *mut c_void,
    f: *const c_void,
    write: ffi::WriteFn,
    context: *mut c_void,
) -> c_int {
    let fitted = &*(f as *const Box<dyn FittedLearner>);
    custom(u).guard(|| {
        let bytes = fitted.save()?;
        write(context, bytes.as_ptr() as *const c_void, bytes.len() as i64);
        Ok(())
    })
}
unsafe extern "C" fn learner_load(
    u: *mut c_void,
    bytes: *const c_void,
    n: i64,
    out: *mut *mut c_void,
) -> c_int {
    let c = custom(u);
    *out = ptr::null_mut();
    c.guard(|| {
        let fitted = c.base().load(slice(bytes as *const u8, n as usize))?;
        *out = Box::into_raw(Box::new(fitted)) as *mut c_void;
        Ok(())
    })
}
