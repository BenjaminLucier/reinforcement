use crate::{ReinforcementError, Result};

/// How a setting changes while learning: [`with_epsilon`](crate::Sarsa::with_epsilon) and
/// [`with_learning_rate`](crate::Sarsa::with_learning_rate) take one.
///
/// A plain number is a schedule that never changes, so `with_epsilon(0.1)` still reads as it
/// did. The others count episodes from 0, the first. As the epsilon of
/// [`EpsilonGreedy`](crate::bandits::EpsilonGreedy), which has no episodes, they count selects.
///
/// ```
/// use reinforcement::environments::TicTacToe;
/// use reinforcement::{Learn, Schedule, Sarsa, evaluate};
///
/// // Try a lot at first, and less and less over the first 10,000 games.
/// let exploring = Schedule::Linear { from: 0.5, to: 0.01, episodes: 10_000 };
/// let sarsa = Sarsa::new().with_epsilon(exploring).with_episodes(20_000);
///
/// let mut game = TicTacToe::new();
/// let policy = sarsa.learn(&mut game)?;
/// assert!(evaluate(&policy, &mut game, 1_000)?.mean_return > 0.8);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Schedule {
    /// The same value throughout.
    Constant(f64),
    /// `from` in the first episode, moving evenly to reach `to` after `episodes` episodes, and
    /// `to` from then on.
    Linear {
        /// The value in the first episode.
        from: f64,
        /// The value after `episodes` episodes, and from then on.
        to: f64,
        /// How many episodes the move takes: at least 1.
        episodes: usize,
    },
    /// `from` in the first episode, and after each episode `decay` times as far from `to` as
    /// before. It nears `to` and never quite reaches it.
    Exponential {
        /// The value in the first episode.
        from: f64,
        /// The value it nears.
        to: f64,
        /// What the distance left to `to` is multiplied by after each episode: from 0 to 1.
        decay: f64,
    },
    /// One over the number of times the action was taken in the state, this time included: 1,
    /// then a half, then a third. As a learning rate it makes a value the plain average of
    /// what was seen. It is a learning rate only, and is refused as an epsilon.
    InverseVisits,
}

impl From<f64> for Schedule {
    fn from(value: f64) -> Self {
        Self::Constant(value)
    }
}

impl Schedule {
    /// The value in `episode`, counted from 0. For `InverseVisits`, which doesn't go by
    /// episodes, the value at a first visit.
    pub(crate) fn at(&self, episode: usize) -> f64 {
        match *self {
            Self::Constant(value) => value,
            Self::Linear { from, to, episodes } => {
                if episode >= episodes {
                    to
                } else {
                    from + (to - from) * (count(episode) / count(episodes))
                }
            }
            Self::Exponential { from, to, decay } => to + (from - to) * power(decay, episode),
            Self::InverseVisits => 1.0,
        }
    }

    /// Checks that every value the schedule takes is `allowed` for the setting called `name`.
    pub(crate) fn check(
        &self,
        name: &'static str,
        allowed: fn(f64) -> bool,
        reason: &'static str,
    ) -> Result<()> {
        let invalid = |reason| Err(ReinforcementError::InvalidParameter { name, reason });
        match *self {
            Self::Constant(value) if !allowed(value) => invalid(reason),
            Self::Linear { from, to, .. } | Self::Exponential { from, to, .. }
                if !(allowed(from) && allowed(to)) =>
            {
                invalid(reason)
            }
            Self::Linear { episodes: 0, .. } => {
                invalid("a linear schedule must take at least 1 episode")
            }
            Self::Exponential { decay, .. } if !(0.0..=1.0).contains(&decay) => {
                invalid("an exponential schedule's decay must be from 0 to 1")
            }
            _ => Ok(()),
        }
    }
}

/// A count as a number to do sums with. Counts here are of episodes, far below 2^53.
#[expect(
    clippy::cast_precision_loss,
    reason = "episodes number far fewer than 2^53"
)]
fn count(n: usize) -> f64 {
    n as f64
}

/// `base` multiplied by itself `exponent` times, by repeated squaring. Only multiplies, so it
/// gives the same answer on every machine, which `powi` does not promise.
fn power(base: f64, mut exponent: usize) -> f64 {
    let (mut result, mut square) = (1.0, base);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= square;
        }
        square *= square;
        exponent >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_is_a_constant() {
        let schedule = Schedule::from(0.3);
        assert_eq!(schedule, Schedule::Constant(0.3));
        assert_eq!(schedule.at(0), 0.3);
        assert_eq!(schedule.at(1_000_000), 0.3);
    }

    #[test]
    fn linear_moves_evenly_and_then_stays() {
        let schedule = Schedule::Linear {
            from: 1.0,
            to: 0.0,
            episodes: 4,
        };
        let values: Vec<f64> = (0..7).map(|episode| schedule.at(episode)).collect();
        assert_eq!(values, [1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn linear_can_rise() {
        let schedule = Schedule::Linear {
            from: 0.25,
            to: 0.75,
            episodes: 2,
        };
        assert_eq!(schedule.at(0), 0.25);
        assert_eq!(schedule.at(1), 0.5);
        assert_eq!(schedule.at(2), 0.75);
    }

    #[test]
    fn exponential_closes_the_same_share_of_the_gap_each_episode() {
        let schedule = Schedule::Exponential {
            from: 1.0,
            to: 0.5,
            decay: 0.5,
        };
        let values: Vec<f64> = (0..4).map(|episode| schedule.at(episode)).collect();
        assert_eq!(values, [1.0, 0.75, 0.625, 0.5625]);
        assert!((schedule.at(200) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn power_multiplies() {
        assert_eq!(power(2.0, 0), 1.0);
        assert_eq!(power(2.0, 10), 1024.0);
        assert_eq!(power(0.5, 3), 0.125);
        assert_eq!(power(0.0, 5), 0.0);
        assert_eq!(power(1.0, usize::MAX), 1.0);
    }
}
