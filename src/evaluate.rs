use std::fmt;

use crate::{Environment, Policy, ReinforcementError, Result};

/// How well a policy did. From [`evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Evaluation {
    /// How many episodes were played.
    pub episodes: usize,
    /// The rewards of an episode added up, averaged over the episodes.
    pub mean_return: f64,
}

impl fmt::Display for Evaluation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mean return {:.3} over {} episodes",
            self.mean_return, self.episodes
        )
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
    let (mut total, mut played) = (0.0, 0.0);
    for _ in 0..episodes {
        let mut state = environment.reset();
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
            if step.done {
                break;
            }
            state = step.state;
        }
        played += 1.0;
    }
    Ok(Evaluation {
        episodes,
        mean_return: total / played,
    })
}
