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
    /// How many of the episodes were cut short, by a time limit or by the cap on steps, rather
    /// than reaching an ending of their own.
    pub truncated: usize,
}

impl fmt::Display for Evaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mean return {:.3} ± {:.3} over {} {}, from {:.3} to {:.3}, {:.1} steps on average",
            self.mean_return,
            self.standard_error,
            self.episodes,
            if self.episodes == 1 {
                "episode"
            } else {
                "episodes"
            },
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
/// The policy plays as it is, with no random actions, and learns nothing from the episodes. An
/// episode that reaches 10,000 steps without ending is cut short there and counted as
/// [`truncated`](Evaluation::truncated), so a policy that goes round in a loop can't make this
/// run for ever. [`Evaluator`] changes the cap.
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
    Evaluator::new().evaluate(policy, environment, episodes)
}

/// The settings of [`evaluate`]: for evaluating with a cap on steps other than the default.
///
/// An episode that reaches `max_steps` steps without ending is cut short there, as a
/// [`TimeLimit`](crate::environments::TimeLimit) would cut it, and counted as
/// [`truncated`](Evaluation::truncated). An episode that ends of its own accord on that very step
/// counts as ended.
///
/// ```
/// use reinforcement::{Evaluator, Policy};
/// # use reinforcement::{Environment, Step};
/// # /// Walks along a line that has no end, at 1 a step.
/// # struct Line;
/// # impl Environment for Line {
/// #     type State = ();
/// #     type Action = ();
/// #     fn reset(&mut self) {}
/// #     fn actions(&self, _state: &()) -> Vec<()> {
/// #         vec![()]
/// #     }
/// #     fn step(&mut self, _action: &()) -> Step<()> {
/// #         Step { state: (), reward: 1.0, end: None }
/// #     }
/// # }
///
/// /// Takes the first action listed.
/// struct First;
///
/// impl Policy<(), ()> for First {
///     fn act<'a>(&self, _state: &(), actions: &'a [()]) -> Option<&'a ()> {
///         actions.first()
///     }
/// }
///
/// // `Line` never ends an episode. Each is cut short at the cap.
/// let report = Evaluator::new().with_max_steps(50).evaluate(&First, &mut Line, 3)?;
/// assert_eq!(report.truncated, 3);
/// assert_eq!(report.mean_length, 50.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Evaluator {
    max_steps: usize,
}

impl Evaluator {
    /// A cap of 10,000 steps an episode: far more than an episode of the environments in this
    /// crate takes, and few enough that a policy that loops costs a moment, not for ever.
    ///
    /// ```
    /// use reinforcement::Evaluator;
    ///
    /// assert_eq!(Evaluator::new(), Evaluator::new().with_max_steps(10_000));
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self { max_steps: 10_000 }
    }

    /// The most steps an episode may take before it is cut short. At least 1.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Plays `episodes` episodes of `environment` with `policy` and reports how it did, as
    /// [`evaluate`] does, with this cap on steps.
    ///
    /// # Errors
    ///
    /// Those of [`evaluate`], and `InvalidParameter` if `max_steps` is 0.
    pub fn evaluate<E, P>(
        &self,
        policy: &P,
        environment: &mut E,
        episodes: usize,
    ) -> Result<Evaluation>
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
        if self.max_steps == 0 {
            return Err(ReinforcementError::InvalidParameter {
                name: "max_steps",
                reason: "must be at least 1",
            });
        }
        let mut returns = Returns::default();
        // Every reward added up, in the order they came, for the mean.
        let (mut rewards, mut steps, mut truncated) = (0.0, 0.0, 0);
        for _ in 0..episodes {
            let mut state = environment.reset();
            let mut total = 0.0;
            for taken in 1..=self.max_steps {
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
                    // The cap is reached, and the episode would go on.
                    None if taken == self.max_steps => truncated += 1,
                    None => state = step.state,
                }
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
}

impl Default for Evaluator {
    /// The same as [`Evaluator::new`].
    fn default() -> Self {
        Self::new()
    }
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
