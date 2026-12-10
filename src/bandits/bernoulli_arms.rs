use crate::random::Random;

/// Arms to try a bandit on: each pays 1 with its own chance, and 0 otherwise.
///
/// ```
/// use reinforcement::bandits::{Bandit, BernoulliArms, Ucb1};
///
/// let mut arms = BernoulliArms::new(vec![0.3, 0.8]).with_seed(1);
/// let mut bandit = Ucb1::new(arms.arms());
/// let mut regret = 0.0;
/// for _ in 0..1_000 {
///     let arm = bandit.select();
///     bandit.update(arm, arms.pull(arm))?;
///     regret += arms.regret(arm);
/// }
/// // Far less than the 500 of pulling at random.
/// assert!(regret < 50.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone)]
pub struct BernoulliArms {
    chances: Vec<f64>,
    random: Random,
}

impl BernoulliArms {
    /// Arms that pay 1 with these `chances`, in order, and a seed of 0.
    ///
    /// # Panics
    ///
    /// If there are no chances, or one isn't from 0 to 1.
    ///
    /// ```
    /// use reinforcement::bandits::BernoulliArms;
    ///
    /// let mut arms = BernoulliArms::new(vec![0.0, 1.0]);
    /// assert_eq!(arms.pull(0), 0.0);
    /// assert_eq!(arms.pull(1), 1.0);
    /// ```
    pub fn new(chances: Vec<f64>) -> Self {
        assert!(!chances.is_empty(), "there must be at least one arm");
        assert!(
            chances.iter().all(|chance| (0.0..=1.0).contains(chance)),
            "each chance must be from 0 to 1"
        );
        Self {
            chances,
            random: Random::new(0),
        }
    }

    /// The seed of the pulls. The same seed and pulls give the same rewards.
    ///
    /// ```
    /// use reinforcement::bandits::BernoulliArms;
    ///
    /// let mut a = BernoulliArms::new(vec![0.5]).with_seed(9);
    /// let mut b = BernoulliArms::new(vec![0.5]).with_seed(9);
    /// assert!((0..100).all(|_| a.pull(0) == b.pull(0)));
    /// ```
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }

    /// Pulls `arm`: 1 with its chance, and 0 otherwise.
    ///
    /// # Panics
    ///
    /// If there is no such arm.
    ///
    /// ```
    /// use reinforcement::bandits::BernoulliArms;
    ///
    /// let mut arms = BernoulliArms::new(vec![0.25]);
    /// let paid: f64 = (0..10_000).map(|_| arms.pull(0)).sum();
    /// assert!((paid - 2_500.0).abs() < 200.0);
    /// ```
    pub fn pull(&mut self, arm: usize) -> f64 {
        let chance = self.chances[arm];
        if self.random.unit() < chance {
            1.0
        } else {
            0.0
        }
    }

    /// How many arms there are.
    ///
    /// ```
    /// use reinforcement::bandits::BernoulliArms;
    ///
    /// assert_eq!(BernoulliArms::new(vec![0.1, 0.2, 0.3]).arms(), 3);
    /// ```
    pub fn arms(&self) -> usize {
        self.chances.len()
    }

    /// The chance that `arm` pays 1, which is also what it pays on average.
    ///
    /// # Panics
    ///
    /// If there is no such arm.
    ///
    /// ```
    /// use reinforcement::bandits::BernoulliArms;
    ///
    /// assert_eq!(BernoulliArms::new(vec![0.1, 0.2]).chance(1), 0.2);
    /// ```
    pub fn chance(&self, arm: usize) -> f64 {
        self.chances[arm]
    }

    /// What pulling `arm` loses on average against pulling the best arm: the best chance less
    /// the arm's. Summed over pulls, it is the regret, the usual measure of a bandit.
    ///
    /// # Panics
    ///
    /// If there is no such arm.
    ///
    /// ```
    /// use reinforcement::bandits::BernoulliArms;
    ///
    /// let arms = BernoulliArms::new(vec![0.25, 0.75]);
    /// assert_eq!(arms.regret(0), 0.5);
    /// assert_eq!(arms.regret(1), 0.0);
    /// ```
    pub fn regret(&self, arm: usize) -> f64 {
        let best = self.chances.iter().copied().fold(0.0, f64::max);
        best - self.chances[arm]
    }
}
