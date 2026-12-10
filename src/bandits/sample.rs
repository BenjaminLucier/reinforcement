//! Draws from the normal, gamma and beta distributions, for Thompson sampling.
//!
//! Built only on uniform draws, arithmetic, `sqrt` and `libm`, so the same seed gives the same
//! draws on every platform: `f64::ln` and `f64::powf` don't promise that.

use crate::random::Random;

/// From the standard normal: mean 0, variance 1. Marsaglia's polar method, keeping one of the
/// pair it makes.
pub(super) fn normal(random: &mut Random) -> f64 {
    loop {
        let u = 2.0 * random.unit() - 1.0;
        let v = 2.0 * random.unit() - 1.0;
        let s = u * u + v * v;
        if s > 0.0 && s < 1.0 {
            return u * (-2.0 * libm::log(s) / s).sqrt();
        }
    }
}

/// From the gamma distribution of `shape` above 0, with a scale of 1: mean and variance
/// `shape`. Marsaglia and Tsang's method, with the boost `u^(1/shape)` for a shape below 1.
#[expect(
    clippy::many_single_char_names,
    reason = "the names of Marsaglia and Tsang's paper, to check against it"
)]
pub(super) fn gamma(random: &mut Random, shape: f64) -> f64 {
    if shape < 1.0 {
        // Gamma(a) is Gamma(a + 1) times U^(1/a). U is above 0, so the power is defined.
        let u = 1.0 - random.unit();
        return gamma(random, shape + 1.0) * libm::pow(u, 1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal(random);
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v = v * v * v;
        // Above 0, so its logarithm is defined.
        let u = 1.0 - random.unit();
        let squared = x * x;
        if u < 1.0 - 0.0331 * squared * squared
            || libm::log(u) < 0.5 * squared + d * (1.0 - v + libm::log(v))
        {
            return d * v;
        }
    }
}

/// From the beta distribution with shapes `alpha` and `beta`, both above 0: mean
/// `alpha / (alpha + beta)`. A gamma draw for each, as a share of their sum.
pub(super) fn beta(random: &mut Random, alpha: f64, beta: f64) -> f64 {
    let x = gamma(random, alpha);
    let y = gamma(random, beta);
    if x + y > 0.0 {
        x / (x + y)
    } else {
        // Both shapes so far below 1 that both draws came out as 0. A beta with such shapes
        // is all but certain to be near 0 or 1, alpha / (alpha + beta) of the time near 1.
        if random.unit() * (alpha + beta) < alpha {
            1.0
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRAWS: usize = 200_000;

    /// The mean and variance of `DRAWS` draws.
    fn moments(mut draw: impl FnMut() -> f64) -> (f64, f64) {
        let draws: Vec<f64> = (0..DRAWS).map(|_| draw()).collect();
        #[expect(clippy::cast_precision_loss, reason = "DRAWS is far below 2^52")]
        let n = DRAWS as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let variance = draws.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        (mean, variance)
    }

    fn near(what: &str, measured: f64, exact: f64, tolerance: f64) {
        assert!(
            (measured - exact).abs() < tolerance,
            "{what}: measured {measured}, exact {exact}"
        );
    }

    #[test]
    fn normal_draws_have_mean_0_and_variance_1() {
        let mut random = Random::new(1);
        let (mean, variance) = moments(|| normal(&mut random));
        near("mean", mean, 0.0, 0.01);
        near("variance", variance, 1.0, 0.02);
    }

    #[test]
    fn gamma_draws_have_mean_and_variance_the_shape() {
        for shape in [0.1, 0.5, 1.0, 2.5, 30.0] {
            let mut random = Random::new(2);
            let (mean, variance) = moments(|| gamma(&mut random, shape));
            // The standard error of the mean is sqrt(shape / DRAWS), under 0.013 here.
            near(
                &format!("mean of shape {shape}"),
                mean,
                shape,
                0.05 * shape.max(1.0),
            );
            near(
                &format!("variance of shape {shape}"),
                variance,
                shape,
                0.05 * shape.max(1.0),
            );
        }
    }

    #[test]
    fn gamma_draws_are_never_negative() {
        let mut random = Random::new(3);
        assert!((0..10_000).all(|_| gamma(&mut random, 0.3) >= 0.0));
    }

    #[test]
    fn beta_draws_have_the_exact_mean_and_variance() {
        for (alpha, beta_) in [(1.0, 1.0), (2.0, 5.0), (0.5, 0.5), (0.3, 3.0), (40.0, 10.0)] {
            let mut random = Random::new(4);
            let (mean, variance) = moments(|| beta(&mut random, alpha, beta_));
            let total = alpha + beta_;
            let exact_variance = alpha * beta_ / (total * total * (total + 1.0));
            near(
                &format!("mean of ({alpha}, {beta_})"),
                mean,
                alpha / total,
                0.005,
            );
            near(
                &format!("variance of ({alpha}, {beta_})"),
                variance,
                exact_variance,
                0.03 * exact_variance,
            );
        }
    }

    #[test]
    fn beta_draws_stay_from_0_to_1_however_small_the_shapes() {
        let mut random = Random::new(5);
        let draws: Vec<f64> = (0..10_000)
            .map(|_| beta(&mut random, 0.001, 0.002))
            .collect();
        assert!(draws.iter().all(|x| (0.0..=1.0).contains(x)));
        // About a third of the draws are near 1.
        let high = draws.iter().filter(|&&x| x > 0.5).count();
        assert!((3_000..3_700).contains(&high), "{high} near 1");
    }

    #[test]
    fn the_same_seed_gives_the_same_draws_on_every_platform() {
        // Pinned from one machine. A platform whose arithmetic differed would fail here.
        let mut random = Random::new(42);
        let draws = [
            normal(&mut random),
            gamma(&mut random, 2.5),
            gamma(&mut random, 0.4),
            beta(&mut random, 3.0, 7.0),
        ];
        assert_eq!(draws, PINNED);
    }

    const PINNED: [f64; 4] = [
        0.492_950_655_252_819_95,
        0.775_123_638_476_054_9,
        0.003_517_048_335_304_126,
        0.215_217_241_076_843_45,
    ];
}
