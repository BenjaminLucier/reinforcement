use super::{Bandit, assert_arms, check, count};
use crate::random::Random;
use crate::{Result, Schedule};

/// Epsilon-greedy: mostly the arm with the best mean, and sometimes a random one, from Sutton
/// and Barto, chapter 2.
///
/// A random arm is pulled `epsilon` of the time, any of them as likely, the best included.
/// Otherwise it is the arm with the highest mean, with ties settled at random. A mean is the
/// plain average of the arm's rewards, or with a step size, a recent-weighted one that follows
/// rewards that drift.
///
/// ```
/// use reinforcement::bandits::{Bandit, BernoulliArms, EpsilonGreedy};
///
/// let mut arms = BernoulliArms::new(vec![0.2, 0.5, 0.7]).with_seed(3);
/// let mut bandit = EpsilonGreedy::new(3).with_epsilon(0.1).with_seed(3);
/// for _ in 0..2_000 {
///     let arm = bandit.select();
///     bandit.update(arm, arms.pull(arm))?;
/// }
/// assert_eq!(bandit.best(), 2);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone)]
pub struct EpsilonGreedy {
    epsilon: Schedule,
    step_size: Option<f64>,
    initial_value: f64,
    means: Vec<f64>,
    pulls: Vec<usize>,
    selects: usize,
    random: Random,
}

impl EpsilonGreedy {
    /// A bandit over `arms` arms, with an `epsilon` of 0.1, plain averages, an initial value of
    /// 0 and a seed of 0.
    ///
    /// # Panics
    ///
    /// If `arms` is 0.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, EpsilonGreedy};
    ///
    /// let bandit = EpsilonGreedy::new(5);
    /// assert_eq!(bandit.arms(), 5);
    /// assert_eq!(bandit.mean(4), 0.0);
    /// ```
    pub fn new(arms: usize) -> Self {
        assert_arms(arms);
        Self {
            epsilon: Schedule::Constant(0.1),
            step_size: None,
            initial_value: 0.0,
            means: vec![0.0; arms],
            pulls: vec![0; arms],
            selects: 0,
            random: Random::new(0),
        }
    }

    /// How often to pull a random arm: from 0, never, to 1, always. A number, or a
    /// [`Schedule`] that counts selects in place of episodes, from 0, the first.
    ///
    /// # Panics
    ///
    /// If a value it takes is outside 0 to 1, or it is [`Schedule::InverseVisits`], which is
    /// for a learning rate.
    ///
    /// ```
    /// use reinforcement::Schedule;
    /// use reinforcement::bandits::EpsilonGreedy;
    ///
    /// // Explore a lot at first, and less and less over the first 1,000 selects.
    /// let falling = Schedule::Linear { from: 0.5, to: 0.01, episodes: 1_000 };
    /// let bandit = EpsilonGreedy::new(3).with_epsilon(falling);
    /// ```
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: impl Into<Schedule>) -> Self {
        let epsilon = epsilon.into();
        assert!(
            epsilon != Schedule::InverseVisits,
            "invalid epsilon: can't go by visits, which is for a learning rate"
        );
        if let Err(error) = epsilon.check(
            "epsilon",
            |epsilon| (0.0..=1.0).contains(&epsilon),
            "must be from 0 to 1",
        ) {
            panic!("{error}");
        }
        self.epsilon = epsilon;
        self
    }

    /// Moves an arm's mean this share of the way to each new reward, so recent rewards count
    /// for more: above 0, and at most 1. Without it, a mean is the plain average of the
    /// rewards, which is right for arms that don't change and slow to follow ones that do.
    ///
    /// # Panics
    ///
    /// If `step_size` isn't above 0 and at most 1.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, EpsilonGreedy};
    ///
    /// let mut bandit = EpsilonGreedy::new(1).with_step_size(0.5);
    /// bandit.update(0, 4.0)?;
    /// // Half way from 0 to 4.
    /// assert_eq!(bandit.mean(0), 2.0);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_step_size(mut self, step_size: f64) -> Self {
        assert!(
            step_size > 0.0 && step_size <= 1.0,
            "invalid step_size: must be above 0 and at most 1"
        );
        self.step_size = Some(step_size);
        self
    }

    /// The mean of an arm before its first reward. Set above any reward, it makes every arm
    /// look better than those already pulled, so each gets pulled, even with an `epsilon` of
    /// 0. Without a step size, the first reward replaces it.
    ///
    /// # Panics
    ///
    /// If `initial_value` is NaN or infinite.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, EpsilonGreedy};
    ///
    /// let mut bandit = EpsilonGreedy::new(3).with_epsilon(0.0).with_initial_value(5.0);
    /// let mut pulled = Vec::new();
    /// for _ in 0..3 {
    ///     let arm = bandit.select();
    ///     bandit.update(arm, 1.0)?;
    ///     pulled.push(arm);
    /// }
    /// pulled.sort();
    /// assert_eq!(pulled, [0, 1, 2]);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_initial_value(mut self, initial_value: f64) -> Self {
        assert!(
            initial_value.is_finite(),
            "invalid initial_value: must be a finite number"
        );
        self.initial_value = initial_value;
        self.means = vec![initial_value; self.means.len()];
        self
    }

    /// The seed of the random pulls and ties. The same seed and calls give the same arms.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, EpsilonGreedy};
    ///
    /// let mut a = EpsilonGreedy::new(10).with_epsilon(1.0).with_seed(7);
    /// let mut b = EpsilonGreedy::new(10).with_epsilon(1.0).with_seed(7);
    /// assert!((0..100).all(|_| a.select() == b.select()));
    /// ```
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }
}

impl Bandit for EpsilonGreedy {
    /// A random arm `epsilon` of the time, and otherwise the arm with the highest mean, with
    /// ties settled at random.
    fn select(&mut self) -> usize {
        let epsilon = self.epsilon.at(self.selects);
        self.selects = self.selects.saturating_add(1);
        if self.random.unit() < epsilon {
            return self.random.below(self.means.len());
        }
        let (mut best, mut highest, mut tied) = (0, f64::NEG_INFINITY, 0);
        for (arm, &mean) in self.means.iter().enumerate() {
            if mean > highest {
                (best, highest, tied) = (arm, mean, 1);
            } else if mean >= highest {
                // Each of the tied arms ends up as likely as the others.
                tied += 1;
                if self.random.below(tied) == 0 {
                    best = arm;
                }
            }
        }
        best
    }

    fn update(&mut self, arm: usize, reward: f64) -> Result<()> {
        check(self.means.len(), arm, reward)?;
        self.pulls[arm] += 1;
        match self.step_size {
            Some(step) => self.means[arm] += step * (reward - self.means[arm]),
            // The first reward replaces the initial value exactly, which moving all the way
            // to it may not.
            None if self.pulls[arm] == 1 => self.means[arm] = reward,
            None => self.means[arm] += (reward - self.means[arm]) / count(self.pulls[arm]),
        }
        Ok(())
    }

    fn arms(&self) -> usize {
        self.means.len()
    }

    fn pulls(&self, arm: usize) -> usize {
        self.pulls[arm]
    }

    /// The average of the arm's rewards, recent-weighted with a step size. The initial value
    /// before its first reward.
    fn mean(&self, arm: usize) -> f64 {
        self.means[arm]
    }
}
