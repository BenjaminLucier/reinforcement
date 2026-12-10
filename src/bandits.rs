//! Multi-armed bandits: which of several arms to pull, learned from the rewards they pay.
//!
//! A bandit is asked and told. [`select`](Bandit::select) says which arm to pull next. The
//! caller pulls it however it likes, a web request or a simulation, and
//! [`update`](Bandit::update)s the bandit with the reward. There is no environment and no loop
//! of the crate's own.
//!
//! ```
//! use reinforcement::bandits::{Bandit, BernoulliArms, ThompsonSampling};
//!
//! // Three arms that pay 1 with these chances, and 0 otherwise.
//! let mut arms = BernoulliArms::new(vec![0.2, 0.5, 0.7]).with_seed(1);
//! let mut bandit = ThompsonSampling::new(3).with_seed(1);
//! for _ in 0..2_000 {
//!     let arm = bandit.select();
//!     bandit.update(arm, arms.pull(arm))?;
//! }
//! assert_eq!(bandit.best(), 2);
//! assert!(bandit.pulls(2) > 1_500);
//! # Ok::<(), reinforcement::ReinforcementError>(())
//! ```
//!
//! [`EpsilonGreedy`] mostly pulls the arm with the best mean and sometimes a random one.
//! [`Ucb1`] pulls the arm whose mean could most plausibly be the highest. [`ThompsonSampling`]
//! pulls each arm as often as it is likely to be the best, for rewards from 0 to 1.
//! [`BernoulliArms`] are arms to try them on.
//!
//! The same settings, seed and calls give the same arms on every machine.

mod bernoulli_arms;
mod epsilon_greedy;
mod sample;
mod thompson_sampling;
mod ucb1;

pub use bernoulli_arms::BernoulliArms;
pub use epsilon_greedy::EpsilonGreedy;
pub use thompson_sampling::ThompsonSampling;
pub use ucb1::Ucb1;

use crate::{ReinforcementError, Result};

/// A way of choosing which arm to pull: asked with [`select`](Self::select), told with
/// [`update`](Self::update).
///
/// Arms are numbered from 0. Updates need not follow selects one for one. Several selects may
/// come before any update, as when pulls run side by side, and an update may be for an arm the
/// bandit didn't select, as when learning from what was logged before. Only updates count as
/// pulls.
///
/// ```
/// use reinforcement::bandits::{Bandit, EpsilonGreedy, Ucb1};
///
/// // Any bandit, behind the trait.
/// let mut bandits: Vec<Box<dyn Bandit>> =
///     vec![Box::new(EpsilonGreedy::new(2)), Box::new(Ucb1::new(2))];
/// for bandit in &mut bandits {
///     // From a log: arm 1 paid 1 and arm 0 paid nothing.
///     bandit.update(1, 1.0)?;
///     bandit.update(0, 0.0)?;
///     assert_eq!(bandit.best(), 1);
/// }
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
pub trait Bandit {
    /// The arm to pull next. It takes `&mut self` because it may draw random numbers.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, Ucb1};
    ///
    /// let mut bandit = Ucb1::new(3);
    /// assert!(bandit.select() < 3);
    /// ```
    fn select(&mut self) -> usize;

    /// Learns that pulling `arm` paid `reward`.
    ///
    /// # Errors
    ///
    /// [`InvalidParameter`](ReinforcementError::InvalidParameter) for an arm that isn't one of
    /// the bandit's, and [`NonFiniteReward`](ReinforcementError::NonFiniteReward) for a reward
    /// that is NaN or infinite. A bandit may refuse other rewards too: Thompson sampling takes
    /// them from 0 to 1. A refused update changes nothing.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, Ucb1};
    ///
    /// let mut bandit = Ucb1::new(2);
    /// bandit.update(1, 0.5)?;
    /// assert!(bandit.update(2, 0.5).is_err());
    /// assert!(bandit.update(0, f64::NAN).is_err());
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    fn update(&mut self, arm: usize, reward: f64) -> Result<()>;

    /// How many arms there are.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, Ucb1};
    ///
    /// assert_eq!(Ucb1::new(4).arms(), 4);
    /// ```
    fn arms(&self) -> usize;

    /// How many rewards `arm` has had: the updates for it, whether or not it was selected.
    ///
    /// # Panics
    ///
    /// If `arm` isn't one of the bandit's.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, Ucb1};
    ///
    /// let mut bandit = Ucb1::new(2);
    /// bandit.select();
    /// assert_eq!(bandit.pulls(0), 0);
    /// bandit.update(0, 1.0)?;
    /// assert_eq!(bandit.pulls(0), 1);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    fn pulls(&self, arm: usize) -> usize;

    /// The reward the bandit expects from `arm`, from what it has been told. Each bandit says
    /// what it is for an arm with no pulls.
    ///
    /// # Panics
    ///
    /// If `arm` isn't one of the bandit's.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, Ucb1};
    ///
    /// let mut bandit = Ucb1::new(2);
    /// bandit.update(0, 1.0)?;
    /// bandit.update(0, 0.0)?;
    /// assert_eq!(bandit.mean(0), 0.5);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    fn mean(&self, arm: usize) -> f64;

    /// The arm with the highest [`mean`](Self::mean) among those pulled so far, with ties to
    /// the lowest arm. Arm 0 if none has been pulled.
    ///
    /// ```
    /// use reinforcement::bandits::{Bandit, EpsilonGreedy};
    ///
    /// // Hopeful about arms never pulled, but the best is chosen from those that were.
    /// let mut bandit = EpsilonGreedy::new(3).with_initial_value(5.0);
    /// assert_eq!(bandit.best(), 0);
    /// bandit.update(2, 1.0)?;
    /// assert_eq!(bandit.best(), 2);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    fn best(&self) -> usize {
        let mut best: Option<(usize, f64)> = None;
        for arm in (0..self.arms()).filter(|&arm| self.pulls(arm) > 0) {
            let mean = self.mean(arm);
            if best.is_none_or(|(_, highest)| mean > highest) {
                best = Some((arm, mean));
            }
        }
        best.map_or(0, |(arm, _)| arm)
    }
}

/// Refuses an `arm` that isn't below `arms` and a `reward` that is NaN or infinite.
fn check(arms: usize, arm: usize, reward: f64) -> Result<()> {
    if arm >= arms {
        return Err(ReinforcementError::InvalidParameter {
            name: "arm",
            reason: "must be below the number of arms",
        });
    }
    if !reward.is_finite() {
        return Err(ReinforcementError::NonFiniteReward { value: reward });
    }
    Ok(())
}

/// Panics if there are no arms.
fn assert_arms(arms: usize) {
    assert!(arms > 0, "a bandit needs at least one arm");
}

/// A count as a number to do sums with. Counts here are of pulls, far below 2^53.
#[expect(
    clippy::cast_precision_loss,
    reason = "pulls number far fewer than 2^53"
)]
fn count(n: usize) -> f64 {
    n as f64
}
