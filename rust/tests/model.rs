//! The safe interface end to end; needs no Python.
use ngboost::*;
use std::sync::Arc;

const P: usize = 4;

fn data(n: usize, seed: u32) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let x: Vec<f64> = (0..n * P).map(|_| rng.normal(0.0, 1.0)).collect();
    let y = x
        .chunks(P)
        .map(|r| r[0] + (0.4 * r[1]).exp() * rng.normal(0.0, 1.0))
        .collect();
    (x, y)
}
fn set(n: usize, seed: u32) -> Dataset {
    let (x, y) = data(n, seed);
    Dataset::dense(&x, P).unwrap().with_target(&y).unwrap()
}
fn options(n: usize) -> Options {
    Options::new()
        .set("n_estimators", n)
        .unwrap()
        .set("learning_rate", 0.1)
        .unwrap()
}

#[test]
fn both_engines_save_and_continue() {
    let (train, test) = (set(600, 1), set(200, 2));
    for method in ["exact", "hist"] {
        let mut seen = 0;
        let o = options(30).set("tree_method", method).unwrap();
        let mut model = Trainer::new()
            .validation(&test)
            .on_iteration(|i, _, v| {
                assert!(i == seen && v.is_some());
                seen += 1;
                Control::Continue
            })
            .train(&o, &train)
            .unwrap();
        assert_eq!(
            (
                seen,
                model.n_iterations(),
                model.n_params(),
                model.val_loss().len()
            ),
            (30, 30, 2, 30)
        );
        assert!(model.best_iteration().is_some());
        let params = model.predict_params(&test).unwrap();
        let mut copy = Model::from_bytes(&model.to_bytes().unwrap(), None, None).unwrap();
        assert_eq!(copy.predict_params(&test).unwrap(), params);
        assert_ne!(model.predict_params_at(&test, 5).unwrap(), params);
        // the score is that of the whole model: the loss the fit reported last, or
        // lower (the loss of an iteration is taken before its step)
        let on_validation = model.score(&test).unwrap();
        assert!(on_validation <= *model.val_loss().last().unwrap());
        assert!(on_validation < model.val_loss()[0] - 0.05);
        assert_eq!(model.predict_params_at(&test, 1000).unwrap(), params);
        let start = model.predict_params_at(&test, 0).unwrap();
        assert!(start.len() == params.len() && start[0] == start[2] && start[1] == start[3]);
        for m in [&mut model, &mut copy] {
            Trainer::new().train_more(m, 5, &train).unwrap();
        }
        assert_eq!(copy.n_iterations(), 35);
        assert_eq!(copy.predict(&test).unwrap(), model.predict(&test).unwrap());
        let sum: f64 = model.feature_importances().unwrap().iter().sum();
        assert!((sum - 2.0).abs() < 1e-9);
    }
}

#[test]
fn distribution_functions() {
    let d = Dist::new(&Options::new().set("distribution", "Gamma").unwrap()).unwrap();
    let params = [0.5, -0.2, 1.0, 0.3];
    let q = d.quantile(&params, 0.7).unwrap();
    assert!(d
        .cdf(&params, &q)
        .unwrap()
        .iter()
        .all(|c| (c - 0.7).abs() < 1e-10));
    let mean = d.mean(&params).unwrap();
    assert!((mean[0] - (0.7f64).exp()).abs() < 1e-12);
    let draws: f64 = {
        let mut rng = Rng::new(3);
        (0..20000)
            .map(|_| d.sample(&params[..2], &mut rng).unwrap()[0])
            .sum::<f64>()
            / 20000.0
    };
    assert!((draws - mean[0]).abs() < 0.05);
    assert_eq!(distribution_names().len(), 24);
}

#[test]
fn classification_sparse_survival() {
    let (x, y) = data(300, 5);
    let classes: Vec<f64> = y
        .iter()
        .map(|v| {
            if *v > 0.5 {
                2.0
            } else {
                (*v > -0.5) as i32 as f64
            }
        })
        .collect();
    let d = Dataset::dense(&x, P)
        .unwrap()
        .with_target(&classes)
        .unwrap();
    let m = Model::train(&options(20).set("distribution", "Categorical").unwrap(), &d).unwrap();
    assert_eq!(m.n_classes(), 3);
    let p = m.predict_proba(&d).unwrap();
    assert!(p
        .chunks(3)
        .all(|r| (r.iter().sum::<f64>() - 1.0).abs() < 1e-12));
    let right = m
        .predict(&d)
        .unwrap()
        .iter()
        .zip(&classes)
        .filter(|(a, b)| a == b)
        .count();
    assert!(right > 200);

    let dense: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 3 == 0 { 0.0 } else { *v })
        .collect();
    let (mut indptr, mut indices, mut values) = (vec![0i64], vec![], vec![]);
    for row in dense.chunks(P) {
        for (j, v) in row.iter().enumerate().filter(|(_, v)| **v != 0.0) {
            indices.push(j as i64);
            values.push(*v);
        }
        indptr.push(indices.len() as i64);
    }
    let sparse = Dataset::csr(&indptr, &indices, &values, P)
        .unwrap()
        .with_target(&y)
        .unwrap();
    let full = Dataset::dense(&dense, P).unwrap().with_target(&y).unwrap();
    let o = options(5).set("tree_method", "hist").unwrap();
    assert_eq!(
        Model::train(&o, &sparse).unwrap().predict(&full).unwrap(),
        Model::train(&o, &full).unwrap().predict(&sparse).unwrap()
    );

    let time: Vec<f64> = y.iter().map(|v| v.exp()).collect();
    let event: Vec<bool> = (0..300).map(|i| i % 3 != 0).collect();
    let d = Dataset::dense(&x, P)
        .unwrap()
        .with_target(&time)
        .unwrap()
        .with_event(&event)
        .unwrap();
    let m = Model::train(&options(10).set("distribution", "LogNormal").unwrap(), &d).unwrap();
    assert!(m.score(&d).unwrap().is_finite());
}

/// Normal with a fixed scale of 1, by hand.
struct Unit {
    fail: Option<&'static str>,
}
impl Distribution for Unit {
    fn n_params(&self) -> usize {
        1
    }
    fn fit(&self, t: Targets, params: &mut [f64]) -> CustomResult {
        params[0] = t.y.iter().sum::<f64>() / t.y.len() as f64;
        Ok(())
    }
    fn score(&self, p: &[f64], t: Targets, out: &mut [f64]) -> CustomResult {
        for i in 0..out.len() {
            out[i] = 0.5 * (t.y[i] - p[i]).powi(2);
        }
        Ok(())
    }
    fn d_score(&self, p: &[f64], t: Targets, out: &mut [f64]) -> CustomResult {
        match self.fail {
            Some("panic") => panic!("on purpose"),
            Some(e) => return Err(e.into()),
            None => {}
        }
        for i in 0..out.len() {
            out[i] = p[i] - t.y[i];
        }
        Ok(())
    }
    fn has_metric(&self) -> bool {
        true
    }
    fn metric(&self, _: &[f64], out: &mut [f64]) -> CustomResult {
        // as the built-in one: with exactly 1, a step of 2 ties in the line search
        out.fill(1.0 + 1e-5);
        Ok(())
    }
    fn mean(&self, p: &[f64], out: &mut [f64]) -> CustomResult {
        out.copy_from_slice(p);
        Ok(())
    }
}

/// Least squares on one feature.
struct Line {
    feature: usize,
    slope: f64,
    level: f64,
}
impl FittedLearner for Line {
    fn predict(&self, x: Columns, out: &mut [f64]) -> CustomResult {
        for (o, v) in out.iter_mut().zip(x.column(self.feature)) {
            *o = self.level + self.slope * *v as f64;
        }
        Ok(())
    }
    fn save(&self) -> std::result::Result<Vec<u8>, CustomError> {
        Ok([self.feature as f64, self.slope, self.level]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect())
    }
}
struct Lines;
impl Learner for Lines {
    fn fit(
        &self,
        _: usize,
        x: Columns,
        g: &[f64],
        _: Option<&[f64]>,
        _: u32,
    ) -> std::result::Result<Box<dyn FittedLearner>, CustomError> {
        let n = g.len() as f64;
        let level = g.iter().sum::<f64>() / n;
        let best = (0..x.n_features())
            .map(|j| {
                let c = x.column(j);
                let xy: f64 = c.iter().zip(g).map(|(a, b)| *a as f64 * (b - level)).sum();
                let xx: f64 = c.iter().map(|a| (*a as f64).powi(2)).sum();
                (xy * xy / xx, j, xy / xx)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or("no features")?;
        Ok(Box::new(Line {
            feature: best.1,
            slope: best.2,
            level,
        }))
    }
    fn load(&self, b: &[u8]) -> std::result::Result<Box<dyn FittedLearner>, CustomError> {
        let v: Vec<f64> = b
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        match v[..] {
            [f, slope, level] => Ok(Box::new(Line {
                feature: f as usize,
                slope,
                level,
            })),
            _ => Err("bad line".into()),
        }
    }
}

#[test]
fn custom_code() {
    let train = set(500, 1);
    let (dist, lines): (Arc<dyn Distribution>, Arc<dyn Learner>) =
        (Arc::new(Unit { fail: None }), Arc::new(Lines));
    let mine = Trainer::new()
        .distribution(dist.clone())
        .learner(lines.clone())
        .train(&options(40), &train)
        .unwrap();
    let loss = mine.train_loss();
    assert!(loss[39] < loss[0] - 0.2);
    let bytes = mine.to_bytes().unwrap();
    assert_eq!(
        Model::from_bytes(&bytes, None, None).unwrap_err().kind,
        ErrorKind::Invalid
    );
    let again = Model::from_bytes(&bytes, Some(dist.clone()), Some(lines)).unwrap();
    assert_eq!(
        again.predict(&train).unwrap(),
        mine.predict(&train).unwrap()
    );
    drop((mine, again));

    // the same distribution, built in
    let a = Trainer::new()
        .distribution(dist)
        .train(&options(10), &train)
        .unwrap();
    let b = Model::train(
        &options(10).set("distribution", "NormalFixedVar").unwrap(),
        &train,
    )
    .unwrap();
    for (u, v) in a
        .predict(&train)
        .unwrap()
        .iter()
        .zip(b.predict(&train).unwrap())
    {
        assert!((u - v).abs() < 1e-9);
    }
}

/// Two independent normals with scale 1; the metric is sampled.
struct Pair;
impl Distribution for Pair {
    fn n_params(&self) -> usize {
        2
    }
    fn fit(&self, t: Targets, params: &mut [f64]) -> CustomResult {
        assert_eq!(t.y_dim, 2);
        params.fill(0.0);
        for (i, y) in t.y.iter().enumerate() {
            params[i % 2] += y / (t.y.len() / 2) as f64;
        }
        Ok(())
    }
    fn score(&self, p: &[f64], t: Targets, out: &mut [f64]) -> CustomResult {
        for (o, (p, y)) in out.iter_mut().zip(p.chunks(2).zip(t.y.chunks(2))) {
            *o = 0.5 * ((p[0] - y[0]).powi(2) + (p[1] - y[1]).powi(2));
        }
        Ok(())
    }
    fn d_score(&self, p: &[f64], t: Targets, out: &mut [f64]) -> CustomResult {
        for (o, (p, y)) in out.iter_mut().zip(p.iter().zip(t.y)) {
            *o = p - y;
        }
        Ok(())
    }
    fn has_sample(&self) -> bool {
        true
    }
    fn sample(&self, p: &[f64], rng: &mut Rng, out: &mut [f64]) -> CustomResult {
        assert_eq!(out.len(), p.len());
        for (o, p) in out.iter_mut().zip(p) {
            *o = rng.normal(*p, 1.0);
        }
        Ok(())
    }
    fn mean(&self, p: &[f64], out: &mut [f64]) -> CustomResult {
        out.copy_from_slice(p); // panics unless the lengths agree
        Ok(())
    }
}

#[test]
fn custom_multivariate() {
    let (x, y) = data(400, 1);
    let both: Vec<f64> = y
        .iter()
        .zip(x.chunks(P))
        .flat_map(|(y, r)| [*y, -2.0 * r[2]])
        .collect();
    let d = Dataset::dense(&x, P)
        .unwrap()
        .with_targets(&both, 2)
        .unwrap();
    let m = Trainer::new()
        .distribution(Arc::new(Pair))
        .train(&options(30), &d)
        .unwrap();
    assert!(m.train_loss()[29] < 0.5 * m.train_loss()[0]);
    let mean = m.predict(&d).unwrap();
    assert_eq!(mean, m.predict_params(&d).unwrap());
    let again = Model::from_bytes(&m.to_bytes().unwrap(), Some(Arc::new(Pair)), None).unwrap();
    assert_eq!(again.predict(&d).unwrap(), mean);
}

#[test]
fn errors_and_panics() {
    let train = set(100, 1);
    let e = Trainer::new()
        .distribution(Arc::new(Unit {
            fail: Some("my error"),
        }))
        .train(&options(3), &train)
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::Callback);
    assert!(e.to_string().ends_with("my error"));
    let fit = || {
        Trainer::new()
            .distribution(Arc::new(Unit {
                fail: Some("panic"),
            }))
            .train(&options(3), &train)
            .map(|_| ())
    };
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(fit)).unwrap_err();
    assert_eq!(*panic.downcast_ref::<&str>().unwrap(), "on purpose");
    let stopped = Trainer::new()
        .on_iteration(|i, _, _| {
            if i == 2 {
                Control::Stop
            } else {
                Control::Continue
            }
        })
        .train(&options(9), &train)
        .unwrap();
    assert_eq!(stopped.n_iterations(), 3);

    assert!(Options::new().set("nope", 1).is_err());
    assert!(Dataset::dense(&[1.0; 5], 2).is_err());
    assert!(Dataset::csr(&[0, 5], &[0], &[1.0], 2).is_err());
    assert_eq!(Model::load("/nonexistent").unwrap_err().kind, ErrorKind::Io);
    assert_eq!(
        Model::from_bytes(b"NGBOOST1 and nothing useful", None, None)
            .unwrap_err()
            .kind,
        ErrorKind::Io
    );
    assert!(device_available("cpu"));
}

#[test]
fn distributed() {
    // three workers with a share of the rows each; here they are threads
    let (x, y) = data(900, 1);
    let shards: Vec<Dataset> = (0..3)
        .map(|r| {
            Dataset::dense(&x[r * 300 * P..(r + 1) * 300 * P], P)
                .unwrap()
                .with_target(&y[r * 300..(r + 1) * 300])
                .unwrap()
        })
        .collect();
    let base = || {
        options(20)
            .set("tree_method", "hist")
            .unwrap()
            .set("col_sample", 0.75)
            .unwrap()
    };
    let mut tracker = Tracker::with(3, 0, std::time::Duration::from_secs(60)).unwrap();
    let port = tracker.port();
    let models: Vec<Model> = std::thread::scope(|s| {
        let workers: Vec<_> = shards
            .iter()
            .enumerate()
            .map(|(rank, shard)| {
                s.spawn(move || {
                    let o = base()
                        .set("n_workers", 3)
                        .unwrap()
                        .set("worker_rank", rank)
                        .unwrap();
                    Model::train(&o.set("tracker_port", port as u32).unwrap(), shard).unwrap()
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    tracker.wait().unwrap();
    let all = Dataset::dense(&x, P).unwrap().with_target(&y).unwrap();
    let single = Model::train(&base(), &all)
        .unwrap()
        .predict_params(&all)
        .unwrap();
    for m in &models {
        assert_eq!(m.predict_params(&all).unwrap(), single);
    }
}

#[test]
fn shared_between_threads() {
    let (train, test) = (set(300, 1), set(100, 2));
    let model = Model::train(&options(10), &train).unwrap();
    let want = model.predict_params(&test).unwrap();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| assert_eq!(model.predict_params(&test).unwrap(), want));
        }
    });
}
