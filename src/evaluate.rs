use std::fmt;

use crate::{End, Environment, Policy, ReinforcementError, Result};

/// How well a policy did. From [`evaluate`].
///
/// A return is the rewards of an episode added up, with no discount.
///
/// ```
/// use reinforcement::environments::CliffWalking;
/// use reinforcement::{Learn, QLearning, evaluate};
///
/// let mut cliff = CliffWalking::new();
/// let policy = QLearning::new().with_learning_rate(0.5).with_episodes(500).learn(&mut cliff)?;
///
/// // The cliff has no luck in it, so every episode goes the same way.
/// let report = evaluate(&policy, &mut cliff, 10)?;
/// assert_eq!(report.mean_return, -13.0);
/// assert_eq!(report.standard_deviation, 0.0);
/// assert_eq!((report.lowest_return, report.highest_return), (-13.0, -13.0));
/// assert_eq!(report.mean_length, 13.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct Evaluation {
    /// How many episodes were played.
    pub episodes: usize,
    /// The rewards of an episode added up, averaged over the episodes.
    pub mean_return: f64,
    /// How far the returns spread around their mean: their sample standard deviation, which
    /// divides by one less than the number of episodes. 0 for a single episode.
    pub standard_deviation: f64,
    /// How far the mean return might be from the policy's true mean: the standard deviation
    /// over the square root of the number of episodes. 0 for a single episode.
    pub standard_error: f64,
    /// The lowest return of an episode.
    pub lowest_return: f64,
    /// The highest return of an episode.
    pub highest_return: f64,
    /// The number of steps in an episode, averaged over the episodes.
    pub mean_length: f64,
    /// How many of the episodes were cut short, by a time limit say, rather than reaching an
    /// ending of their own.
    pub truncated: usize,
}

impl fmt::Display for Evaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mean return {:.3} ± {:.3} over {} episodes, from {:.3} to {:.3}, {:.1} steps on \
             average",
            self.mean_return,
            self.standard_error,
            self.episodes,
            self.lowest_return,
            self.highest_return,
            self.mean_length,
        )?;
        if self.truncated > 0 {
            write!(f, ", {} truncated", self.truncated)?;
        }
        Ok(())
    }
}

/// Plays `episodes` episodes of `environment` with `policy` and reports how it did.
///
/// The policy plays as it is, with no random actions, and learns nothing from the episodes.
///
/// ```
/// use reinforcement::environments::TicTacToe;
/// use reinforcement::{Learn, Sarsa, evaluate};
///
/// let mut game = TicTacToe::new();
/// let policy = Sarsa::new().with_episodes(20_000).learn(&mut game)?;
///
/// let report = evaluate(&policy, &mut game, 500)?;
/// assert_eq!(report.episodes, 500);
/// assert!(report.lowest_return >= -1.0 && report.highest_return <= 1.0);
/// println!("{report}");
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
///
/// # Errors
///
/// `InvalidParameter` if `episodes` is 0, `NoActions` if the environment lists no action or the
/// policy chooses none in a state where the episode isn't over, and `NonFiniteReward` for a
/// reward that is NaN or infinite.
pub fn evaluate<E, P>(policy: &P, environment: &mut E, episodes: usize) -> Result<Evaluation>
where
    E: Environment,
    P: Policy<E::State, E::Action>,
{
    if episodes == 0 {
        return Err(ReinforcementError::InvalidParameter {
            name: "episodes",
            reason: "must be at least 1",
        });
    }
    let mut returns = Returns::default();
    // Every reward added up, in the order they came, for the mean.
    let (mut rewards, mut steps, mut truncated) = (0.0, 0.0, 0);
    for _ in 0..episodes {
        let mut state = environment.reset();
        let mut total = 0.0;
        loop {
            let actions = environment.actions(&state);
            let action = policy
                .act(&state, &actions)
                .ok_or(ReinforcementError::NoActions)?;
            let step = environment.step(action);
            if !step.reward.is_finite() {
                return Err(ReinforcementError::NonFiniteReward { value: step.reward });
            }
            total += step.reward;
            rewards += step.reward;
            steps += 1.0;
            match step.end {
                Some(End::Terminated) => break,
                Some(End::Truncated) => {
                    truncated += 1;
                    break;
                }
                None => {}
            }
            state = step.state;
        }
        returns.add(total);
    }
    let standard_deviation = returns.standard_deviation();
    Ok(Evaluation {
        episodes,
        mean_return: rewards / returns.count,
        standard_deviation,
        standard_error: standard_deviation / returns.count.sqrt(),
        lowest_return: returns.lowest,
        highest_return: returns.highest,
        mean_length: steps / returns.count,
        truncated,
    })
}

/// The returns so far. Their spread is kept by Welford's method, which stays accurate where the
/// returns are large and close together. It only adds, multiplies and divides, and the square
/// root is exact to the last bit, so the same returns give the same numbers on every machine.
///
/// Its running mean is for the spread only. The mean reported is every reward added up over the
/// count, which the running mean can differ from in the last bit.
struct Returns {
    count: f64,
    /// Welford's running mean.
    mean: f64,
    /// The squared distances from the mean, added up.
    squares: f64,
    lowest: f64,
    highest: f64,
}

impl Default for Returns {
    fn default() -> Self {
        Self {
            count: 0.0,
            mean: 0.0,
            squares: 0.0,
            lowest: f64::INFINITY,
            highest: f64::NEG_INFINITY,
        }
    }
}

impl Returns {
    fn add(&mut self, value: f64) {
        self.count += 1.0;
        let before = value - self.mean;
        self.mean += before / self.count;
        self.squares += before * (value - self.mean);
        self.lowest = self.lowest.min(value);
        self.highest = self.highest.max(value);
    }

    /// The sample standard deviation, 0 for one return.
    fn standard_deviation(&self) -> f64 {
        if self.count < 2.0 {
            0.0
        } else {
            (self.squares / (self.count - 1.0)).sqrt()
        }
    }
}
