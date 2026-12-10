use crate::{End, Environment, Step};

/// Cuts the episodes of an environment short after a number of steps.
///
/// A step that reaches the limit says the episode was [`Truncated`](End::Truncated), unless it
/// ended of its own accord on that very step. An algorithm then learns from that step as it
/// would have had the episode gone on, so the limit doesn't change what the states are worth.
///
/// For that to hold, what happens next must not depend on how many steps are left. If it
/// does, the count belongs in the state, and running out is an ending like any other.
///
/// ```
/// use reinforcement::environments::TimeLimit;
/// use reinforcement::{End, Environment, Step};
///
/// /// Walks along a line that has no end.
/// struct Line {
///     position: u64,
/// }
///
/// impl Environment for Line {
///     type State = u64;
///     type Action = ();
///
///     fn reset(&mut self) -> u64 {
///         self.position = 0;
///         0
///     }
///
///     fn actions(&self, _state: &u64) -> Vec<()> {
///         vec![()]
///     }
///
///     fn step(&mut self, _action: &()) -> Step<u64> {
///         self.position += 1;
///         Step { state: self.position, reward: 1.0, end: None }
///     }
/// }
///
/// let mut line = TimeLimit::new(Line { position: 0 }, 3);
/// line.reset();
/// assert_eq!(line.step(&()).end, None);
/// assert_eq!(line.step(&()).end, None);
/// assert_eq!(line.step(&()).end, Some(End::Truncated));
/// ```
#[derive(Debug, Clone)]
pub struct TimeLimit<E> {
    environment: E,
    limit: usize,
    steps: usize,
}

impl<E> TimeLimit<E> {
    /// `environment`, with episodes of at most `limit` steps.
    ///
    /// # Panics
    ///
    /// If `limit` is 0, which leaves no room for a step.
    pub fn new(environment: E, limit: usize) -> Self {
        assert!(limit > 0, "a time limit must allow at least one step");
        Self {
            environment,
            limit,
            steps: 0,
        }
    }

    /// The environment, without its limit.
    pub fn into_inner(self) -> E {
        self.environment
    }
}

impl<E: Environment> Environment for TimeLimit<E> {
    type State = E::State;
    type Action = E::Action;

    fn reset(&mut self) -> E::State {
        self.steps = 0;
        self.environment.reset()
    }

    fn actions(&self, state: &E::State) -> Vec<E::Action> {
        self.environment.actions(state)
    }

    fn step(&mut self, action: &E::Action) -> Step<E::State> {
        let mut step = self.environment.step(action);
        self.steps += 1;
        if step.end.is_none() && self.steps >= self.limit {
            step.end = Some(End::Truncated);
        }
        step
    }
}
