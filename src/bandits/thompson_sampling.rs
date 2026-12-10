use super::{Bandit, assert_arms, check, sample};
use crate::random::Random;
use crate::{ReinforcementError, Result};

/// Thompson sampling with a beta distribution for each arm, for rewards from 0 to 1: each arm
/// is pulled as often as it is likely to be the best.
///
/// Each arm's chance of paying is a Beta(alpha, beta), which starts as the prior, Beta(1, 1)
/// unless set: every chance as likely as any other. A reward `r` adds `r` to the arm's alpha
/// and `1 - r` to its beta, so a 1 is a success and a 0 a failure. To select, it draws one
/// chance for each arm from its beta and takes the highest, with ties to the lowest arm.
///
/// ```
/// use reinforcement::bandits::{Bandit, BernoulliArms, ThompsonSampling};
///
/// let mut arms = BernoulliArms::new(vec![0.45, 0.55]).with_seed(2);
/// let mut bandit = ThompsonSampling::new(2).with_seed(2);
/// for _ in 0..5_000 {
///     let arm = bandit.select();
///     bandit.update(arm, arms.pull(arm))?;
/// }
/// assert_eq!(bandit.best(), 1);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone)]
pub struct ThompsonSampling {
    prior: (f64, f64),
    alphas: Vec<f64>,
    betas: Vec<f64>,
    pulls: Vec<usize>,
    random: Random,
}

impl ThompsonSampling {
    /// A bandit over `arms` arms, with a Beta(1, 1) prior and a seed of 0.
    ///
    /// # Panics
    ///
    /// If `arms` is 0.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, ThompsonSampling};
    ///
    /// let bandit = ThompsonSampling::new(3);
    /// assert_eq!(bandit.posterior(0), (1.0, 1.0));
    /// assert_eq!(bandit.mean(0), 0.5);
    /// ```
    pub fn new(arms: usize) -> Self {
        assert_arms(arms);
        Self {
            prior: (1.0, 1.0),
            alphas: vec![1.0; arms],
            betas: vec![1.0; arms],
            pulls: vec![0; arms],
            random: Random::new(0),
        }
    }

    /// What each arm's chance of paying is taken to be before its first reward:
    /// Beta(`alpha`, `beta`), both above 0. Its mean is `alpha / (alpha + beta)`, and the
    /// larger the two, the more rewards it takes to move it. Below 1, it leans towards chances
    /// near 0 and 1.
    ///
    /// # Panics
    ///
    /// If `alpha` or `beta` isn't a finite number above 0.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, ThompsonSampling};
    ///
    /// // As if each arm had paid 1 once in ten pulls.
    /// let bandit = ThompsonSampling::new(2).with_prior(1.0, 9.0);
    /// assert_eq!(bandit.mean(1), 0.1);
    /// ```
    #[must_use]
    pub fn with_prior(mut self, alpha: f64, beta: f64) -> Self {
        let valid = |shape: f64| shape.is_finite() && shape > 0.0;
        assert!(
            valid(alpha) && valid(beta),
            "invalid prior: alpha and beta must be finite numbers above 0"
        );
        let (old_alpha, old_beta) = self.prior;
        for (arm, (a, b)) in self.alphas.iter_mut().zip(&mut self.betas).enumerate() {
            if self.pulls[arm] == 0 {
                (*a, *b) = (alpha, beta);
            } else {
                // Keep what the rewards added.
                (*a, *b) = (*a - old_alpha + alpha, *b - old_beta + beta);
            }
        }
        self.prior = (alpha, beta);
        self
    }

    /// The seed of the draws. The same seed and calls give the same arms.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, ThompsonSampling};
    ///
    /// let mut a = ThompsonSampling::new(10).with_seed(7);
    /// let mut b = ThompsonSampling::new(10).with_seed(7);
    /// assert!((0..100).all(|_| a.select() == b.select()));
    /// ```
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }

    /// The arm's Beta(alpha, beta): the prior, plus the rewards to alpha and what each fell
    /// short of 1 to beta.
    ///
    /// # Panics
    ///
    /// If `arm` isn't one of the bandit's.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, ThompsonSampling};
    ///
    /// let mut bandit = ThompsonSampling::new(1);
    /// bandit.update(0, 1.0)?;
    /// bandit.update(0, 0.25)?;
    /// assert_eq!(bandit.posterior(0), (2.25, 1.75));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn posterior(&self, arm: usize) -> (f64, f64) {
        (self.alphas[arm], self.betas[arm])
    }
}

impl Bandit for ThompsonSampling {
    /// The arm whose draw from its beta is highest, with ties to the lowest arm.
    fn select(&mut self) -> usize {
        let (mut best, mut highest) = (0, f64::NEG_INFINITY);
        for (arm, (&alpha, &beta)) in self.alphas.iter().zip(&self.betas).enumerate() {
            let draw = sample::beta(&mut self.random, alpha, beta);
            if draw > highest {
                (best, highest) = (arm, draw);
            }
        }
        best
    }

    /// Adds `reward` to the arm's alpha and `1 - reward` to its beta.
    ///
    /// # Errors
    ///
    /// As for any bandit, and [`InvalidParameter`](ReinforcementError::InvalidParameter) for a
    /// reward below 0 or above 1.
    fn update(&mut self, arm: usize, reward: f64) -> Result<()> {
        check(self.alphas.len(), arm, reward)?;
        if !(0.0..=1.0).contains(&reward) {
            return Err(ReinforcementError::InvalidParameter {
                name: "reward",
                reason: "must be from 0 to 1 for Thompson sampling",
            });
        }
        self.pulls[arm] += 1;
        self.alphas[arm] += reward;
        self.betas[arm] += 1.0 - reward;
        Ok(())
    }

    fn arms(&self) -> usize {
        self.alphas.len()
    }

    fn pulls(&self, arm: usize) -> usize {
        self.pulls[arm]
    }

    /// The mean of the arm's beta, `alpha / (alpha + beta)`: the prior's mean before its first
    /// reward, and `(s + 1) / (n + 2)` with the default prior after `n` pulls that paid `s`.
    fn mean(&self, arm: usize) -> f64 {
        self.alphas[arm] / (self.alphas[arm] + self.betas[arm])
    }
}
