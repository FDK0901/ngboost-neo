//! cargo run --release --example quickstart
use ngboost::{Dataset, Model, Options, Rng};

fn main() -> ngboost::Result<()> {
    let (n, p) = (2000, 3);
    let mut rng = Rng::new(1);
    let x: Vec<f64> = (0..n * p).map(|_| rng.normal(0.0, 1.0)).collect();
    // the noise grows with the second feature
    let y: Vec<f64> = x
        .chunks(p)
        .map(|r| 2.0 * r[0] + (0.5 * r[1]).exp() * rng.normal(0.0, 1.0))
        .collect();
    let split = 1500;
    let train = Dataset::dense(&x[..split * p], p)?.with_target(&y[..split])?;
    let test = Dataset::dense(&x[split * p..], p)?.with_target(&y[split..])?;

    let options = Options::new()
        .set("distribution", "Normal")?
        .set("n_estimators", 100)?
        .set("learning_rate", 0.05)?;
    let model = Model::train(&options, &train)?;
    let params = model.predict_params(&test)?;
    let dist = model.distribution()?;
    let (low, high) = (dist.quantile(&params, 0.1)?, dist.quantile(&params, 0.9)?);
    let inside = y[split..]
        .iter()
        .zip(low.iter().zip(&high))
        .filter(|(y, (l, h))| *y > l && *y < h)
        .count();
    println!("libngboost {}: {model:?}", ngboost::version());
    println!(
        "held-out score {:.3}; {:.1}% of the targets inside the 80% interval",
        model.score(&test)?,
        100.0 * inside as f64 / (n - split) as f64
    );
    Ok(())
}
