use super::{Bandit, assert_arms, check, count};
use crate::Result;

/// UCB1: the arm whose mean could most plausibly be the highest, from Auer, Cesa-Bianchi and
/// Fischer, 2002.
///
/// Each arm is pulled once first, the lowest first. After that it is the arm with the highest
/// `mean + c * sqrt(ln t / n)`, where `n` is the arm's pulls, `t` all the pulls, and `c` the
/// exploration constant, `sqrt(2)` unless set. The less an arm has been pulled, the more its
/// mean is given the benefit of the doubt. Ties go to the lowest arm.
///
/// It draws no random numbers, so it selects the same arm again until it is updated.
///
/// ```
/// use reinforcement::bandits::{Bandit, BernoulliArms, Ucb1};
///
/// let mut arms = BernoulliArms::new(vec![0.2, 0.5, 0.7]).with_seed(5);
/// let mut bandit = Ucb1::new(3);
/// for _ in 0..2_000 {
///     let arm = bandit.select();
///     bandit.update(arm, arms.pull(arm))?;
/// }
/// assert_eq!(bandit.best(), 2);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Ucb1 {
    exploration: f64,
    means: Vec<f64>,
    pulls: Vec<usize>,
    total: usize,
}

impl Ucb1 {
    /// A bandit over `arms` arms, with an exploration constant of `sqrt(2)`.
    ///
    /// # Panics
    ///
    /// If `arms` is 0.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, Ucb1};
    ///
    /// let mut bandit = Ucb1::new(2);
    /// assert_eq!(bandit.select(), 0);
    /// ```
    pub fn new(arms: usize) -> Self {
        assert_arms(arms);
        Self {
            exploration: std::f64::consts::SQRT_2,
            means: vec![0.0; arms],
            pulls: vec![0; arms],
            total: 0,
        }
    }

    /// The exploration constant `c`: 0 or more. Higher pulls arms that look worse more often.
    /// At 0 it is greedy once each arm has been pulled.
    ///
    /// # Panics
    ///
    /// If `exploration` is negative, NaN or infinite.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, Ucb1};
    ///
    /// let mut bandit = Ucb1::new(2).with_exploration(0.0);
    /// bandit.update(0, 0.4)?;
    /// bandit.update(1, 0.6)?;
    /// assert_eq!(bandit.select(), 1);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_exploration(mut self, exploration: f64) -> Self {
        assert!(
            exploration.is_finite() && exploration >= 0.0,
            "invalid exploration: must be a finite number, 0 or more"
        );
        self.exploration = exploration;
        self
    }
}

impl Bandit for Ucb1 {
    /// The lowest arm never pulled, and once there is none, the arm with the highest
    /// `mean + c * sqrt(ln t / n)`, with ties to the lowest arm.
    fn select(&mut self) -> usize {
        if let Some(untried) = self.pulls.iter().position(|&pulls| pulls == 0) {
            return untried;
        }
        let log_total = libm::log(count(self.total));
        let (mut best, mut highest) = (0, f64::NEG_INFINITY);
        for (arm, (&mean, &pulls)) in self.means.iter().zip(&self.pulls).enumerate() {
            let bound = mean + self.exploration * (log_total / count(pulls)).sqrt();
            if bound > highest {
                (best, highest) = (arm, bound);
            }
        }
        best
    }

    fn update(&mut self, arm: usize, reward: f64) -> Result<()> {
        check(self.means.len(), arm, reward)?;
        self.pulls[arm] += 1;
        self.total += 1;
        self.means[arm] += (reward - self.means[arm]) / count(self.pulls[arm]);
        Ok(())
    }

    fn arms(&self) -> usize {
        self.means.len()
    }

    fn pulls(&self, arm: usize) -> usize {
        self.pulls[arm]
    }

    /// The average of the arm's rewards: 0 before its first.
    fn mean(&self, arm: usize) -> f64 {
        self.means[arm]
    }
}
