use std::hash::Hash;

use crate::q_table::value_in;
use crate::random::Random;
use crate::{Environment, Learn, QTable, ReinforcementError, Result};

/// SARSA: learns the value of every state and action by acting, and from what it actually did
/// next.
///
/// It mostly takes the action it values most and sometimes a random one, and what it learns
/// allows for those random actions: it prefers the way that is still safe when it slips. It
/// keeps a table of every state it meets, so it is for environments with few enough states to
/// list.
///
/// ```
/// use reinforcement::environments::TicTacToe;
/// use reinforcement::{Environment, Learn, Policy, Sarsa};
///
/// let mut game = TicTacToe::new();
/// let policy = Sarsa::new().with_episodes(20_000).with_seed(7).learn(&mut game)?;
///
/// let board = game.reset();
/// let free = game.actions(&board);
/// assert!(policy.act(&board, &free).is_some());
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Sarsa {
    learning_rate: f64,
    discount: f64,
    epsilon: f64,
    episodes: usize,
    seed: u64,
}

impl Sarsa {
    /// 10,000 episodes, a `learning_rate` of 0.1, a `discount` of 1, an `epsilon` of 0.1 and a
    /// seed of 0.
    pub fn new() -> Self {
        Self {
            learning_rate: 0.1,
            discount: 1.0,
            epsilon: 0.1,
            episodes: 10_000,
            seed: 0,
        }
    }

    /// How far each step moves a value towards what was just seen: above 0, and at most 1.
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// How much a reward one step later is worth next to one now, from 0 to 1. At 1, only the
    /// total counts, not how soon it comes.
    #[must_use]
    pub fn with_discount(mut self, discount: f64) -> Self {
        self.discount = discount;
        self
    }

    /// How often to take a random action while learning, to try what looks worse: from 0,
    /// never, to 1, always.
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// How many episodes to learn from: at least 1.
    #[must_use]
    pub fn with_episodes(mut self, episodes: usize) -> Self {
        self.episodes = episodes;
        self
    }

    /// The seed of the random actions. The same seed gives the same table, if the environment
    /// repeats itself too.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn check(&self) -> Result<()> {
        let invalid = |name, reason| Err(ReinforcementError::InvalidParameter { name, reason });
        if !(self.learning_rate > 0.0 && self.learning_rate <= 1.0) {
            return invalid("learning_rate", "must be above 0 and at most 1");
        }
        if !(0.0..=1.0).contains(&self.discount) {
            return invalid("discount", "must be from 0 to 1");
        }
        if !(0.0..=1.0).contains(&self.epsilon) {
            return invalid("epsilon", "must be from 0 to 1");
        }
        if self.episodes == 0 {
            return invalid("episodes", "must be at least 1");
        }
        Ok(())
    }
}

impl Default for Sarsa {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for Sarsa
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    type Learned = QTable<E::State, E::Action>;

    fn learn(&self, environment: &mut E) -> Result<Self::Learned> {
        self.check()?;
        let mut table = QTable::new();
        let mut random = Random::new(self.seed);

        for _ in 0..self.episodes {
            let mut state = environment.reset();
            let mut action = self.choose(&table, environment, &state, &mut random)?;
            loop {
                let step = environment.step(&action);
                if !step.reward.is_finite() {
                    return Err(ReinforcementError::NonFiniteReward { value: step.reward });
                }
                if step.done {
                    let value = table.value_mut(&state, &action);
                    *value += self.learning_rate * (step.reward - *value);
                    break;
                }
                // The action it will really take next, random or not, is the one it learns from.
                let next = self.choose(&table, environment, &step.state, &mut random)?;
                let target = step.reward + self.discount * table.value(&step.state, &next);
                let value = table.value_mut(&state, &action);
                *value += self.learning_rate * (target - *value);
                state = step.state;
                action = next;
            }
        }
        Ok(table)
    }
}

impl Sarsa {
    /// The action to take in `state` while learning: a random one `epsilon` of the time, and
    /// otherwise the one valued most, with ties settled at random.
    fn choose<E>(
        &self,
        table: &QTable<E::State, E::Action>,
        environment: &E,
        state: &E::State,
        random: &mut Random,
    ) -> Result<E::Action>
    where
        E: Environment,
        E::State: Eq + Hash,
        E::Action: Clone + Eq + Hash,
    {
        let actions = environment.actions(state);
        if actions.is_empty() {
            return Err(ReinforcementError::NoActions);
        }
        if random.unit() < self.epsilon {
            return Ok(actions[random.below(actions.len())].clone());
        }
        let row = table.row(state);
        let (mut best, mut highest, mut tied) = (0, f64::NEG_INFINITY, 0);
        for (index, action) in actions.iter().enumerate() {
            let value = value_in(row, action);
            if value > highest {
                (best, highest, tied) = (index, value, 1);
            } else if value >= highest {
                // Each of the tied actions ends up as likely as the others.
                tied += 1;
                if random.below(tied) == 0 {
                    best = index;
                }
            }
        }
        Ok(actions[best].clone())
    }
}
