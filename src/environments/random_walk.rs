use crate::random::Random;
use crate::{End, Environment, Model, Step, Transition};

/// A walk along a row of states that steps left or right at random, with nothing to decide.
///
/// The states are numbered from 1, left to right, with an end beyond each side: state 0 on
/// the left and one past the last on the right. The walk starts in the middle and each step
/// goes left or right with equal chance. Reaching the right end is worth 1 and the left end
/// 0, and no other step is worth anything.
///
/// There is one action, `()`, so there is no policy to learn. What is learned is what each
/// state is worth: the chance of ending on the right from there. That makes it a test of how
/// well a method learns values, with answers known exactly: [`value`](RandomWalk::value)
/// gives them.
///
/// ```
/// use reinforcement::environments::RandomWalk;
/// use reinforcement::{Environment, Learn, Sarsa};
///
/// // Five states, starting from the third.
/// let mut walk = RandomWalk::new();
/// assert_eq!(walk.reset(), 3);
/// assert_eq!(walk.value(3), 0.5);
///
/// let table = Sarsa::new().with_learning_rate(0.02).learn(&mut walk)?;
/// assert!((table.value(&3, &()) - 0.5).abs() < 0.1);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
///
/// From Sutton and Barto, *Reinforcement Learning: An Introduction*, Example 6.2. Example 7.1
/// is the same walk with 19 states and a left end worth -1:
/// `RandomWalk::new().with_states(19).with_left_reward(-1.0)`.
#[derive(Debug, Clone)]
pub struct RandomWalk {
    states: usize,
    left_reward: f64,
    position: usize,
    random: Random,
}

impl RandomWalk {
    /// Five states, a left end worth 0, and a seed of 0.
    pub fn new() -> Self {
        Self {
            states: 5,
            left_reward: 0.0,
            position: 3,
            random: Random::new(0),
        }
    }

    /// How many states lie between the two ends. The walk starts from the middle one, or the
    /// one left of the middle if there is an even number.
    ///
    /// # Panics
    ///
    /// If `states` is 0, which leaves nowhere to start.
    #[must_use]
    pub fn with_states(mut self, states: usize) -> Self {
        assert!(states > 0, "a random walk must have at least one state");
        self.states = states;
        self.position = self.start();
        self
    }

    /// What reaching the left end is worth. The right end is always worth 1.
    #[must_use]
    pub fn with_left_reward(mut self, left_reward: f64) -> Self {
        self.left_reward = left_reward;
        self
    }

    /// The seed of the steps. The same seed gives the same walks, one after another from the
    /// first.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }

    /// How many states lie between the two ends.
    pub fn states(&self) -> usize {
        self.states
    }

    /// What `state` is really worth: the reward to expect by the end of a walk from there.
    /// It rises evenly from the left end's reward to 1 at the right end, and is 0 at either
    /// end and beyond, where nothing more is to come.
    pub fn value(&self, state: usize) -> f64 {
        if state == 0 || state > self.states {
            return 0.0;
        }
        self.left_reward + (1.0 - self.left_reward) * ratio(state, self.states + 1)
    }

    fn start(&self) -> usize {
        self.states.div_ceil(2)
    }

    /// What a step that lands on `state` is worth.
    fn reward(&self, state: usize) -> f64 {
        if state == 0 {
            self.left_reward
        } else if state > self.states {
            1.0
        } else {
            0.0
        }
    }
}

/// `part` over `whole`. Both count states, far fewer than 2^53.
#[expect(
    clippy::cast_precision_loss,
    reason = "states number far fewer than 2^53"
)]
fn ratio(part: usize, whole: usize) -> f64 {
    part as f64 / whole as f64
}

impl Default for RandomWalk {
    fn default() -> Self {
        Self::new()
    }
}

impl Environment for RandomWalk {
    type State = usize;
    type Action = ();

    fn reset(&mut self) -> usize {
        self.position = self.start();
        self.position
    }

    /// The one action, or none at either end.
    fn actions(&self, state: &usize) -> Vec<()> {
        if *state == 0 || *state > self.states {
            Vec::new()
        } else {
            vec![()]
        }
    }

    fn step(&mut self, _action: &()) -> Step<usize> {
        if self.random.below(2) == 0 {
            self.position = self.position.saturating_sub(1);
        } else {
            self.position = (self.position + 1).min(self.states + 1);
        }
        let ended = self.position == 0 || self.position > self.states;
        Step {
            state: self.position,
            reward: self.reward(self.position),
            end: ended.then_some(End::Terminated),
        }
    }
}

impl Model for RandomWalk {
    /// From the left end, 0, to the right end, one past the last state.
    ///
    /// [`RandomWalk::states`] counts the states between the ends, so call this one as
    /// `Model::states(&walk)`.
    fn states(&self) -> Vec<usize> {
        (0..=self.states + 1).collect()
    }

    /// Half the time one state left, and half the time one state right.
    fn transitions(&self, state: &usize, _action: &()) -> Vec<Transition<usize>> {
        [state.saturating_sub(1), (state + 1).min(self.states + 1)]
            .into_iter()
            .map(|next| Transition {
                probability: 0.5,
                state: next,
                reward: self.reward(next),
            })
            .collect()
    }
}
