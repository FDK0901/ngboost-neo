//! Natural gradient boosting for probabilistic prediction: a safe interface to
//! libngboost, the C++ core of `ngboost_neo`, without Python.
//!
//! ```
//! use ngboost::{Dataset, Model, Options, Rng};
//!
//! let mut rng = Rng::new(1);
//! let x: Vec<f64> = (0..600).map(|_| rng.normal(0.0, 1.0)).collect();
//! let y: Vec<f64> = x.chunks(3).map(|r| 2.0 * r[0] + rng.normal(0.0, 0.5)).collect();
//!
//! let train = Dataset::dense(&x, 3)?.with_target(&y)?;
//! let options = Options::new().set("distribution", "Normal")?.set("n_estimators", 100)?;
//! let model = Model::train(&options, &train)?;
//!
//! let mean = model.predict(&train)?;
//! let upper = model.distribution()?.quantile(&model.predict_params(&train)?, 0.95)?;
//! assert!(mean.iter().zip(&upper).all(|(m, u)| m < u));
//! # Ok::<(), ngboost::Error>(())
//! ```
//!
//! Matrices are flat slices, row by row. The options are listed in
//! `include/ngboost.h`.
#![warn(missing_docs)]

mod custom;
pub mod ffi;

pub use custom::{
    Columns, CustomError, CustomResult, Distribution, FittedLearner, Learner, Targets,
};
use custom::{Custom, Raised};
use std::ffi::{CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// The kind of an [`Error`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument, an option or the data.
    Invalid,
    /// Something went wrong while computing.
    Runtime,
    /// A custom distribution, learner or callback failed; see `source()`.
    Callback,
    /// The gradient became non-finite; try a lower `learning_rate`.
    Diverged,
    /// A file, or bytes that are not a model.
    Io,
}

/// An error of the library or of custom code.
#[derive(Debug)]
pub struct Error {
    /// What kind of error.
    pub kind: ErrorKind,
    message: String,
    source: Option<CustomError>,
}

impl Error {
    fn invalid(message: impl Into<String>) -> Self {
        Error {
            kind: ErrorKind::Invalid,
            message: message.into(),
            source: None,
        }
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.source {
            Some(s) => write!(f, "{}: {}", self.message, s),
            None => f.write_str(&self.message),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source
            .as_ref()
            .map(|e| e.as_ref() as &(dyn std::error::Error + 'static))
    }
}

/// The result type of this crate.
pub type Result<T> = std::result::Result<T, Error>;

fn text(p: *const c_char) -> String {
    // SAFETY: the library returns valid, NUL-terminated strings.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn check(code: c_int) -> Result<()> {
    let kind = match code {
        0 => return Ok(()),
        1 => ErrorKind::Invalid,
        3 => ErrorKind::Callback,
        4 => ErrorKind::Diverged,
        5 => ErrorKind::Io,
        _ => ErrorKind::Runtime,
    };
    // SAFETY: no arguments; the string is copied before the next call.
    Err(Error {
        kind,
        message: text(unsafe { ffi::ngb_last_error() }),
        source: None,
    })
}

fn c_string(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::invalid("the text contains a NUL character"))
}
fn path_string(path: &Path) -> Result<CString> {
    c_string(
        path.to_str()
            .ok_or_else(|| Error::invalid("the path is not valid UTF-8"))?,
    )
}
fn expect_len(got: usize, want: usize, what: &str) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "{what}: expected {want} values, got {got}"
        )))
    }
}

/// The version of the library.
pub fn version() -> String {
    // SAFETY: no arguments.
    text(unsafe { ffi::ngb_version() })
}
/// The names of the built-in distributions.
pub fn distribution_names() -> Vec<String> {
    // SAFETY: no arguments.
    text(unsafe { ffi::ngb_distribution_names() })
        .split(',')
        .map(String::from)
        .collect()
}
/// Whether a device ("cpu", "cuda:0", "rocm", "mlx") can be used.
pub fn device_available(device: &str) -> bool {
    // SAFETY: a valid string.
    c_string(device)
        .map(|d| unsafe { ffi::ngb_device_available(d.as_ptr()) } != 0)
        .unwrap_or(false)
}
/// Takes BLAS and LAPACK from this library (an OpenBLAS), for the last bits of the
/// Python package's results on Linux.
///
/// # Safety
/// Loads and runs a shared library, and must not run while another thread uses
/// this crate.
pub unsafe fn use_blas(library: impl AsRef<Path>) -> Result<()> {
    check(ffi::ngb_use_blas(path_string(library.as_ref())?.as_ptr()))
}

/// NumPy's legacy random stream (`numpy.random.RandomState`).
pub struct Rng {
    raw: *mut ffi::ngb_rng,
    owned: bool,
}
// SAFETY: the stream is plain data, used only through &mut self.
unsafe impl Send for Rng {}

impl Rng {
    /// A stream from a seed.
    pub fn new(seed: u32) -> Self {
        let mut raw = ptr::null_mut();
        // SAFETY: a valid out pointer; the call fails only for lack of memory.
        check(unsafe { ffi::ngb_rng_new(seed, &mut raw) }).expect("out of memory");
        Rng { raw, owned: true }
    }
    pub(crate) fn borrowed(raw: *mut ffi::ngb_rng) -> Self {
        Rng { raw, owned: false }
    }
    // SAFETY of the draws: raw is valid as long as self, and access is exclusive.
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        unsafe { ffi::ngb_rng_uniform(self.raw) }
    }
    /// Normal.
    pub fn normal(&mut self, mean: f64, sd: f64) -> f64 {
        unsafe { ffi::ngb_rng_normal(self.raw, mean, sd) }
    }
    /// Gamma; NaN for a negative shape.
    pub fn gamma(&mut self, shape: f64, scale: f64) -> f64 {
        unsafe { ffi::ngb_rng_gamma(self.raw, shape, scale) }
    }
    /// Beta; NaN for parameters that are not positive.
    pub fn beta(&mut self, a: f64, b: f64) -> f64 {
        unsafe { ffi::ngb_rng_beta(self.raw, a, b) }
    }
    /// Binomial; -1 for invalid parameters.
    pub fn binomial(&mut self, n: i64, p: f64) -> i64 {
        unsafe { ffi::ngb_rng_binomial(self.raw, n, p) }
    }
    /// Poisson; -1 for an invalid mean.
    pub fn poisson(&mut self, mean: f64) -> i64 {
        unsafe { ffi::ngb_rng_poisson(self.raw, mean) }
    }
}
impl Drop for Rng {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: created by ngb_rng_new and freed once.
            unsafe { ffi::ngb_rng_free(self.raw) }
        }
    }
}

macro_rules! handle {
    ($name:ident, $raw:ident, $free:ident) => {
        struct $name(*mut ffi::$raw);
        // SAFETY: the library allows an object to be moved between threads and read
        // by several at once; everything that changes it takes &mut here.
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}
        impl Drop for $name {
            fn drop(&mut self) {
                // SAFETY: created by the library and freed once (null is accepted).
                unsafe { ffi::$free(self.0) }
            }
        }
    };
}
handle!(DatasetHandle, ngb_dataset, ngb_dataset_free);
handle!(OptionsHandle, ngb_options, ngb_options_free);
handle!(ModelHandle, ngb_model, ngb_model_free);
handle!(DistHandle, ngb_dist, ngb_dist_free);
handle!(TrackerHandle, ngb_tracker, ngb_tracker_free);

/// Features with their targets, events and weights. The data is copied.
pub struct Dataset(DatasetHandle);

impl Dataset {
    fn shape(len: usize, n_features: usize) -> Result<i64> {
        if n_features == 0 || len % n_features != 0 {
            return Err(Error::invalid(
                "the features are not a whole number of rows",
            ));
        }
        Ok((len / n_features) as i64)
    }
    /// A dense matrix, row by row. NaN means missing.
    pub fn dense(x: &[f64], n_features: usize) -> Result<Self> {
        let n = Self::shape(x.len(), n_features)?;
        let mut h = DatasetHandle(ptr::null_mut());
        // SAFETY: x has n * n_features values.
        check(unsafe { ffi::ngb_dataset_dense(x.as_ptr(), n, n_features as i64, &mut h.0) })?;
        Ok(Dataset(h))
    }
    /// The same from `f32`.
    pub fn dense_f32(x: &[f32], n_features: usize) -> Result<Self> {
        let n = Self::shape(x.len(), n_features)?;
        let mut h = DatasetHandle(ptr::null_mut());
        // SAFETY: x has n * n_features values.
        check(unsafe { ffi::ngb_dataset_dense_f32(x.as_ptr(), n, n_features as i64, &mut h.0) })?;
        Ok(Dataset(h))
    }
    /// Compressed sparse rows: row `i` holds the entries `indptr[i]..indptr[i + 1]`.
    pub fn csr(indptr: &[i64], indices: &[i64], values: &[f64], n_features: usize) -> Result<Self> {
        let last = *indptr
            .last()
            .ok_or_else(|| Error::invalid("indptr is empty"))?;
        if indptr[0] != 0 || indptr.windows(2).any(|w| w[1] < w[0]) {
            return Err(Error::invalid(
                "indptr has to start at 0 and be non-decreasing",
            ));
        }
        expect_len(indices.len(), last as usize, "indices")?;
        expect_len(values.len(), last as usize, "values")?;
        let mut h = DatasetHandle(ptr::null_mut());
        // SAFETY: the lengths were checked against indptr.
        check(unsafe {
            ffi::ngb_dataset_csr(
                indptr.as_ptr(),
                indices.as_ptr(),
                values.as_ptr(),
                indptr.len() as i64 - 1,
                n_features as i64,
                &mut h.0,
            )
        })?;
        Ok(Dataset(h))
    }
    /// Sets one target per row; class numbers 0, 1, ... for classification.
    pub fn with_target(self, y: &[f64]) -> Result<Self> {
        self.with_targets(y, 1)
    }
    /// Sets `y_dim` targets per row, for multivariate distributions.
    pub fn with_targets(self, y: &[f64], y_dim: usize) -> Result<Self> {
        expect_len(y.len(), self.n_rows() * y_dim, "target")?;
        // SAFETY: the length was checked.
        check(unsafe {
            ffi::ngb_dataset_set_target((self.0).0, y.as_ptr(), self.n_rows() as i64, y_dim as i64)
        })?;
        Ok(self)
    }
    /// Marks the rows whose event was observed; the others are right-censored.
    pub fn with_event(self, event: &[bool]) -> Result<Self> {
        expect_len(event.len(), self.n_rows(), "event")?;
        // SAFETY: the length was checked; a bool is one byte, 0 or 1.
        check(unsafe {
            ffi::ngb_dataset_set_event(
                (self.0).0,
                event.as_ptr() as *const u8,
                self.n_rows() as i64,
            )
        })?;
        Ok(self)
    }
    /// Sets the weights of the rows.
    pub fn with_weight(self, weight: &[f64]) -> Result<Self> {
        expect_len(weight.len(), self.n_rows(), "weight")?;
        // SAFETY: the length was checked.
        check(unsafe {
            ffi::ngb_dataset_set_weight((self.0).0, weight.as_ptr(), self.n_rows() as i64)
        })?;
        Ok(self)
    }
    /// The number of rows.
    pub fn n_rows(&self) -> usize {
        // SAFETY: a valid handle.
        unsafe { ffi::ngb_dataset_rows((self.0).0) as usize }
    }
    /// Values per row of the targets; 0 without targets.
    pub fn target_dim(&self) -> usize {
        // SAFETY: a valid handle.
        unsafe { ffi::ngb_dataset_target_dim((self.0).0) as usize }
    }
    /// The number of features.
    pub fn n_features(&self) -> usize {
        // SAFETY: a valid handle.
        unsafe { ffi::ngb_dataset_features((self.0).0) as usize }
    }
}

/// The value of an option.
pub trait OptionValue {
    /// As the library reads it.
    fn to_text(&self) -> String;
}
macro_rules! value {
    ($($t:ty),*) => { $(impl OptionValue for $t { fn to_text(&self) -> String { self.to_string() } })* };
}
value!(str, String, bool, i32, i64, u32, u64, usize);
impl OptionValue for f64 {
    // always with a point, as 1.0 (a fraction) and 1 (a count) can differ
    fn to_text(&self) -> String {
        format!("{self:?}")
    }
}
impl<T: OptionValue + ?Sized> OptionValue for &T {
    fn to_text(&self) -> String {
        (**self).to_text()
    }
}
impl<T: OptionValue> OptionValue for Option<T> {
    fn to_text(&self) -> String {
        self.as_ref().map_or_else(|| "none".into(), T::to_text)
    }
}
impl OptionValue for [f64] {
    fn to_text(&self) -> String {
        self.iter()
            .map(OptionValue::to_text)
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// The options of a fit, set by name.
pub struct Options(OptionsHandle);

impl Options {
    /// The defaults.
    pub fn new() -> Self {
        let mut h = OptionsHandle(ptr::null_mut());
        // SAFETY: a valid out pointer; the call fails only for lack of memory.
        check(unsafe { ffi::ngb_options_new(&mut h.0) }).expect("out of memory");
        Options(h)
    }
    /// Sets one option; an unknown name or an unusable value is an error.
    pub fn set(self, key: &str, value: impl OptionValue) -> Result<Self> {
        let (k, v) = (c_string(key)?, c_string(&value.to_text())?);
        // SAFETY: valid strings and handle.
        check(unsafe { ffi::ngb_options_set((self.0).0, k.as_ptr(), v.as_ptr()) })?;
        Ok(self)
    }
}
impl Default for Options {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether to go on after an iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// Go on.
    Continue,
    /// Stop and keep the model as it is.
    Stop,
}

type OnIteration<'a> = Box<dyn FnMut(usize, f64, Option<f64>) -> Control + 'a>;
type OnLog<'a> = Box<dyn FnMut(&str) + 'a>;

/// A fit with more than options and data: validation data, a custom distribution
/// or learner, callbacks.
#[derive(Default)]
pub struct Trainer<'a> {
    validation: Option<&'a Dataset>,
    distribution: Option<Arc<dyn Distribution>>,
    learner: Option<Arc<dyn Learner>>,
    on_iteration: Option<OnIteration<'a>>,
    log: Option<OnLog<'a>>,
}

struct Watch<'t, 'a> {
    on_iteration: Option<&'t mut OnIteration<'a>>,
    log: Option<&'t mut OnLog<'a>>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

unsafe extern "C" fn watch_iteration(user: *mut c_void, i: i64, train: f64, val: f64) -> c_int {
    // SAFETY: user is the Watch of the running call, used by one thread at a time.
    let w = &mut *(user as *mut Watch);
    let Some(f) = w.on_iteration.as_mut() else {
        return 0;
    };
    match catch_unwind(AssertUnwindSafe(|| {
        f(
            i as usize,
            train,
            if val.is_nan() { None } else { Some(val) },
        )
    })) {
        Ok(Control::Continue) => 0,
        Ok(Control::Stop) => 1,
        Err(p) => {
            w.panic = Some(p);
            -1
        }
    }
}
unsafe extern "C" fn watch_log(user: *mut c_void, line: *const c_char) {
    // SAFETY: as above; line is a valid string.
    let w = &mut *(user as *mut Watch);
    if let Some(f) = w.log.as_mut() {
        let line = text(line);
        let _ = catch_unwind(AssertUnwindSafe(|| f(&line)));
    }
}

impl<'a> Trainer<'a> {
    /// Nothing but options and data.
    pub fn new() -> Self {
        Self::default()
    }
    /// Data to follow the validation loss on, and to stop early by.
    pub fn validation(mut self, data: &'a Dataset) -> Self {
        self.validation = Some(data);
        self
    }
    /// Replaces the built-in distribution and score.
    pub fn distribution(mut self, d: Arc<dyn Distribution>) -> Self {
        self.distribution = Some(d);
        self
    }
    /// Replaces the trees.
    pub fn learner(mut self, l: Arc<dyn Learner>) -> Self {
        self.learner = Some(l);
        self
    }
    /// Called after every iteration with the losses.
    pub fn on_iteration(mut self, f: impl FnMut(usize, f64, Option<f64>) -> Control + 'a) -> Self {
        self.on_iteration = Some(Box::new(f));
        self
    }
    /// Receives the progress lines of the option `verbose`.
    pub fn log(mut self, f: impl FnMut(&str) + 'a) -> Self {
        self.log = Some(Box::new(f));
        self
    }

    fn run(
        &mut self,
        custom: &Custom,
        f: impl FnOnce(*const ffi::ngb_callbacks) -> c_int,
    ) -> Result<()> {
        let (some_iteration, some_log) = (self.on_iteration.is_some(), self.log.is_some());
        let mut watch = Watch {
            on_iteration: self.on_iteration.as_mut(),
            log: self.log.as_mut(),
            panic: None,
        };
        let callbacks = ffi::ngb_callbacks {
            user: &mut watch as *mut Watch as *mut c_void,
            on_iteration: if some_iteration {
                Some(watch_iteration)
            } else {
                None
            },
            log: if some_log { Some(watch_log) } else { None },
        };
        let result = custom.check(f(&callbacks));
        if let Some(p) = watch.panic {
            resume_unwind(p);
        }
        result
    }

    /// Runs the fit.
    pub fn train(mut self, options: &Options, data: &Dataset) -> Result<Model> {
        let custom = Custom::new(
            self.distribution.take(),
            self.learner.take(),
            data.target_dim(),
        );
        let (d, l) = (custom.distribution_table(), custom.learner_table());
        let val = self.validation.map_or(ptr::null(), |v| (v.0).0 as *const _);
        let mut h = ModelHandle(ptr::null_mut());
        // SAFETY: valid handles; the library copies the tables, whose `user` is the
        // boxed Custom that the model keeps.
        let result = self.run(&custom, |cb| unsafe {
            ffi::ngb_train(
                (options.0).0,
                (data.0).0,
                val,
                table(&d),
                table(&l),
                cb,
                &mut h.0,
            )
        });
        // the handle is dropped before `custom` on the way out of an error
        let model = Model { handle: h, custom };
        result.map(|_| model)
    }

    /// `n_estimators` more iterations on `model`. Its distribution and learner stay.
    pub fn train_more(
        mut self,
        model: &mut Model,
        n_estimators: usize,
        data: &Dataset,
    ) -> Result<()> {
        let val = self.validation.map_or(ptr::null(), |v| (v.0).0 as *const _);
        let raw = model.handle.0;
        // SAFETY: valid handles; &mut model gives exclusive access.
        self.run(&model.custom, |cb| unsafe {
            ffi::ngb_model_continue(raw, n_estimators as i64, (data.0).0, val, cb)
        })
    }
}

fn table<T>(t: &Option<T>) -> *const T {
    t.as_ref().map_or(ptr::null(), |t| t as *const T)
}

impl Custom {
    /// `check`, with the error the custom code returned, or its panic.
    fn check(&self, code: c_int) -> Result<()> {
        let result = check(code);
        match (result, self.take()) {
            (Err(_), Some(Raised::Panic(p))) => resume_unwind(p),
            (Err(mut e), Some(Raised::Error(source))) => {
                e.source = Some(source);
                Err(e)
            }
            (r, _) => r,
        }
    }
}

/// A fitted model.
pub struct Model {
    // before `custom`, which its learners refer to while they are freed
    handle: ModelHandle,
    custom: Box<Custom>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("n_params", &self.n_params())
            .field("n_features", &self.n_features())
            .field("n_iterations", &self.n_iterations())
            .finish()
    }
}

impl Model {
    /// Fits a model; [`Trainer`] offers more.
    pub fn train(options: &Options, data: &Dataset) -> Result<Model> {
        Trainer::new().train(options, data)
    }
    fn raw(&self) -> *const ffi::ngb_model {
        self.handle.0
    }

    // SAFETY of the calls below: a valid handle, and buffers of the sizes
    // include/ngboost.h states.

    /// Parameters per row.
    pub fn n_params(&self) -> usize {
        unsafe { ffi::ngb_model_n_params(self.raw()) as usize }
    }
    /// The number of features.
    pub fn n_features(&self) -> usize {
        unsafe { ffi::ngb_model_n_features(self.raw()) as usize }
    }
    /// The number of boosting iterations.
    pub fn n_iterations(&self) -> usize {
        unsafe { ffi::ngb_model_n_iterations(self.raw()) as usize }
    }
    /// Values per row of the targets.
    pub fn target_dim(&self) -> usize {
        unsafe { ffi::ngb_model_target_dim(self.raw()) as usize }
    }
    /// The number of classes; 0 for regression.
    pub fn n_classes(&self) -> usize {
        unsafe { ffi::ngb_model_n_classes(self.raw()) as usize }
    }
    /// The iteration with the lowest validation loss.
    pub fn best_iteration(&self) -> Option<usize> {
        usize::try_from(unsafe { ffi::ngb_model_best_iteration(self.raw()) }).ok()
    }
    /// Whether the last fit ran entirely on the device.
    pub fn on_device(&self) -> bool {
        unsafe { ffi::ngb_model_on_device(self.raw()) != 0 }
    }
    fn losses(
        &self,
        f: unsafe extern "C" fn(*const ffi::ngb_model, *mut f64, i64) -> i64,
    ) -> Vec<f64> {
        let n = unsafe { f(self.raw(), ptr::null_mut(), 0) };
        let mut out = vec![0.0; n as usize];
        unsafe { f(self.raw(), out.as_mut_ptr(), n) };
        out
    }
    /// The training loss of each iteration of the last fit.
    pub fn train_loss(&self) -> Vec<f64> {
        self.losses(ffi::ngb_model_train_loss)
    }
    /// The validation loss of each iteration of the last fit.
    pub fn val_loss(&self) -> Vec<f64> {
        self.losses(ffi::ngb_model_val_loss)
    }

    fn fill(
        &self,
        x: &Dataset,
        max_iter: Option<usize>,
        width: usize,
        f: unsafe extern "C" fn(
            *const ffi::ngb_model,
            *const ffi::ngb_dataset,
            i64,
            *mut f64,
        ) -> c_int,
    ) -> Result<Vec<f64>> {
        let mut out = vec![0.0; x.n_rows() * width];
        // 0 gives the starting distribution, as the reference's max_iter=0
        let iterations = match max_iter {
            Some(n) => n as i64,
            None => -1,
        };
        self.custom
            .check(unsafe { f(self.raw(), (x.0).0, iterations, out.as_mut_ptr()) })?;
        Ok(out)
    }
    /// The internal parameters of each row.
    pub fn predict_params(&self, x: &Dataset) -> Result<Vec<f64>> {
        self.fill(x, None, self.n_params(), ffi::ngb_model_predict_params)
    }
    /// The same after the first `max_iter` iterations; 0 gives the starting parameters.
    pub fn predict_params_at(&self, x: &Dataset, max_iter: usize) -> Result<Vec<f64>> {
        self.fill(
            x,
            Some(max_iter),
            self.n_params(),
            ffi::ngb_model_predict_params,
        )
    }
    /// The mean of each row, or the most likely class.
    pub fn predict(&self, x: &Dataset) -> Result<Vec<f64>> {
        self.fill(x, None, self.target_dim(), ffi::ngb_model_predict)
    }
    /// The class probabilities of each row.
    pub fn predict_proba(&self, x: &Dataset) -> Result<Vec<f64>> {
        self.fill(x, None, self.n_classes(), ffi::ngb_model_predict_proba)
    }
    /// The mean score of data with targets; lower is better.
    pub fn score(&self, data: &Dataset) -> Result<f64> {
        let mut out = 0.0;
        self.custom
            .check(unsafe { ffi::ngb_model_score(self.raw(), (data.0).0, -1, &mut out) })?;
        Ok(out)
    }
    /// The importance of each feature, for each parameter in turn.
    pub fn feature_importances(&self) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.n_params() * self.n_features()];
        check(unsafe { ffi::ngb_model_feature_importances(self.raw(), out.as_mut_ptr()) })?;
        Ok(out)
    }
    /// The built-in distribution of the model, to use with its parameters.
    pub fn distribution(&self) -> Result<Dist> {
        let mut h = DistHandle(ptr::null_mut());
        check(unsafe { ffi::ngb_model_dist(self.raw(), &mut h.0) })?;
        Ok(Dist(h))
    }

    /// Writes the model to a file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path_string(path.as_ref())?;
        self.custom
            .check(unsafe { ffi::ngb_model_save(self.raw(), path.as_ptr()) })
    }
    /// The model as bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut size = 0;
        self.custom
            .check(unsafe { ffi::ngb_model_to_bytes(self.raw(), ptr::null_mut(), 0, &mut size) })?;
        let mut out = vec![0u8; size as usize];
        self.custom.check(unsafe {
            ffi::ngb_model_to_bytes(self.raw(), out.as_mut_ptr() as *mut c_void, size, &mut size)
        })?;
        expect_len(size as usize, out.len(), "model size")?;
        Ok(out)
    }
    /// Reads a model written by [`save`](Self::save), from any language.
    pub fn load(path: impl AsRef<Path>) -> Result<Model> {
        Self::load_with(path, None, None)
    }
    /// The same for a model trained with a custom distribution or learner.
    pub fn load_with(
        path: impl AsRef<Path>,
        distribution: Option<Arc<dyn Distribution>>,
        learner: Option<Arc<dyn Learner>>,
    ) -> Result<Model> {
        let path = path_string(path.as_ref())?;
        Self::read(distribution, learner, |d, l, out| unsafe {
            ffi::ngb_model_load(path.as_ptr(), d, l, out)
        })
    }
    /// The inverse of [`to_bytes`](Self::to_bytes).
    pub fn from_bytes(
        bytes: &[u8],
        distribution: Option<Arc<dyn Distribution>>,
        learner: Option<Arc<dyn Learner>>,
    ) -> Result<Model> {
        Self::read(distribution, learner, |d, l, out| unsafe {
            ffi::ngb_model_from_bytes(
                bytes.as_ptr() as *const c_void,
                bytes.len() as i64,
                d,
                l,
                out,
            )
        })
    }
    fn read(
        distribution: Option<Arc<dyn Distribution>>,
        learner: Option<Arc<dyn Learner>>,
        f: impl FnOnce(
            *const ffi::ngb_distribution,
            *const ffi::ngb_learner,
            *mut *mut ffi::ngb_model,
        ) -> c_int,
    ) -> Result<Model> {
        let custom = Custom::new(distribution, learner, 1);
        let (d, l) = (custom.distribution_table(), custom.learner_table());
        let mut h = ModelHandle(ptr::null_mut());
        custom.check(f(table(&d), table(&l), &mut h.0))?;
        let model = Model { handle: h, custom };
        model
            .custom
            .y_dim
            .store(model.target_dim(), Ordering::Relaxed);
        Ok(model)
    }
}

/// The meeting point of the workers of one distributed fit.
///
/// Each worker, in this process or in others, trains on its own rows with the
/// options `n_workers`, `worker_rank` (all different, from 0), `tracker_host` and
/// `tracker_port`, and every worker ends with the same model. The session ends
/// when the tracker is dropped.
pub struct Tracker(TrackerHandle);

impl Tracker {
    /// Listens on a free port for `n_workers` workers, which have ten minutes to
    /// show up.
    pub fn start(n_workers: usize) -> Result<Self> {
        Self::with(n_workers, 0, std::time::Duration::from_secs(600))
    }
    /// Listens on the given port (0: a free one), waiting at most `timeout` for
    /// the workers to show up.
    pub fn with(n_workers: usize, port: u16, timeout: std::time::Duration) -> Result<Self> {
        let mut h = TrackerHandle(ptr::null_mut());
        let seconds = timeout.as_secs().clamp(1, i32::MAX as u64) as c_int;
        // SAFETY: a valid out pointer.
        check(unsafe {
            ffi::ngb_tracker_start(n_workers as i64, port as c_int, seconds, &mut h.0)
        })?;
        Ok(Tracker(h))
    }
    /// The port the workers connect to.
    pub fn port(&self) -> u16 {
        // SAFETY: a valid handle.
        unsafe { ffi::ngb_tracker_port((self.0).0) as u16 }
    }
    /// Waits for the workers to finish; an error if one of them failed.
    pub fn wait(&mut self) -> Result<()> {
        // SAFETY: a valid handle, used exclusively.
        check(unsafe { ffi::ngb_tracker_wait((self.0).0) })
    }
}

/// A built-in distribution, as functions of the internal parameters
/// (`n_params` values per row).
pub struct Dist(DistHandle);

impl Dist {
    /// From the options `distribution`, `score`, `size` and the `*_df` constants.
    pub fn new(options: &Options) -> Result<Self> {
        let mut h = DistHandle(ptr::null_mut());
        // SAFETY: a valid handle and out pointer.
        check(unsafe { ffi::ngb_dist_new((options.0).0, &mut h.0) })?;
        Ok(Dist(h))
    }
    fn raw(&self) -> *const ffi::ngb_dist {
        (self.0).0
    }
    // SAFETY of the calls below: a valid handle, and lengths checked against it.

    /// Parameters per row.
    pub fn n_params(&self) -> usize {
        unsafe { ffi::ngb_dist_n_params(self.raw()) as usize }
    }
    /// The number of classes; 0 for regression.
    pub fn n_classes(&self) -> usize {
        unsafe { ffi::ngb_dist_n_classes(self.raw()) as usize }
    }
    /// Values per row of the targets.
    pub fn target_dim(&self) -> usize {
        unsafe { ffi::ngb_dist_target_dim(self.raw()) as usize }
    }
    fn rows(&self, params: &[f64]) -> Result<usize> {
        if params.is_empty() || params.len() % self.n_params() != 0 {
            return Err(Error::invalid("params is not a whole number of rows"));
        }
        Ok(params.len() / self.n_params())
    }
    /// The parameters that describe the targets without any features.
    pub fn fit(&self, y: &[f64]) -> Result<Vec<f64>> {
        let n = y.len() / self.target_dim();
        expect_len(y.len(), n * self.target_dim(), "y")?;
        let mut out = vec![0.0; self.n_params()];
        check(unsafe { ffi::ngb_dist_fit(self.raw(), y.as_ptr(), n as i64, out.as_mut_ptr()) })?;
        Ok(out)
    }
    /// The score of each target, such as its negative log density.
    pub fn score(&self, params: &[f64], y: &[f64]) -> Result<Vec<f64>> {
        let n = self.rows(params)?;
        expect_len(y.len(), n * self.target_dim(), "y")?;
        let mut out = vec![0.0; n];
        check(unsafe {
            ffi::ngb_dist_score(
                self.raw(),
                params.as_ptr(),
                y.as_ptr(),
                ptr::null(),
                n as i64,
                out.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }
    /// The mean of each row.
    pub fn mean(&self, params: &[f64]) -> Result<Vec<f64>> {
        let n = self.rows(params)?;
        let mut out = vec![0.0; n * self.target_dim()];
        check(unsafe {
            ffi::ngb_dist_mean(self.raw(), params.as_ptr(), n as i64, out.as_mut_ptr())
        })?;
        Ok(out)
    }
    /// The class probabilities of each row.
    pub fn proba(&self, params: &[f64]) -> Result<Vec<f64>> {
        let n = self.rows(params)?;
        let mut out = vec![0.0; n * self.n_classes()];
        check(unsafe {
            ffi::ngb_dist_proba(self.raw(), params.as_ptr(), n as i64, out.as_mut_ptr())
        })?;
        Ok(out)
    }
    /// The probability of a value up to `y`, for each row.
    pub fn cdf(&self, params: &[f64], y: &[f64]) -> Result<Vec<f64>> {
        let n = self.rows(params)?;
        expect_len(y.len(), n, "y")?;
        let mut out = vec![0.0; n];
        check(unsafe {
            ffi::ngb_dist_cdf(
                self.raw(),
                params.as_ptr(),
                y.as_ptr(),
                n as i64,
                out.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }
    /// The quantile at level `q` of each row.
    pub fn quantile(&self, params: &[f64], q: f64) -> Result<Vec<f64>> {
        let n = self.rows(params)?;
        let (levels, mut out) = (vec![q; n], vec![0.0; n]);
        check(unsafe {
            ffi::ngb_dist_quantile(
                self.raw(),
                params.as_ptr(),
                levels.as_ptr(),
                n as i64,
                out.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }
    /// One draw per row.
    pub fn sample(&self, params: &[f64], rng: &mut Rng) -> Result<Vec<f64>> {
        let n = self.rows(params)?;
        let mut out = vec![0.0; n * self.target_dim()];
        check(unsafe {
            ffi::ngb_dist_sample(
                self.raw(),
                params.as_ptr(),
                n as i64,
                rng.raw,
                out.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }
}

// Rng is neither shared nor tied to its thread; models and data can be shared.
#[allow(dead_code)]
fn assert_threads() {
    fn both<T: Send + Sync>(_: PhantomData<T>) {}
    both(PhantomData::<(Dataset, Options, Model, Dist)>);
}
