use std::hash::Hash;

use crate::tabular::{Settings, Target};
use crate::{Environment, Learn, QTable, Result, Schedule};

/// Expected SARSA: learns the value of every state and action by acting, and from the average
/// of what it could do next.
///
/// Like [`Sarsa`](crate::Sarsa) it learns the values of the way it acts while learning, random
/// actions included. Where SARSA learns from the one action it happened to take next, this
/// averages over all of them, each counted as often as it would be chosen. That takes the
/// luck of the next action out of every step, so its values settle more steadily and it can
/// take a higher `learning_rate`. With an `epsilon` of 0 it is
/// [`QLearning`](crate::QLearning). It keeps a table of every state it meets, so it is for
/// environments with few enough states to list.
///
/// ```
/// use reinforcement::environments::TicTacToe;
/// use reinforcement::{ExpectedSarsa, Learn, evaluate};
///
/// let mut game = TicTacToe::new();
/// let policy = ExpectedSarsa::new().with_episodes(20_000).learn(&mut game)?;
///
/// // A win is worth 1, a draw 0 and a loss -1.
/// assert!(evaluate(&policy, &mut game, 1_000)?.mean_return > 0.8);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectedSarsa {
    settings: Settings,
}

impl ExpectedSarsa {
    /// 10,000 episodes, a `learning_rate` of 0.1, a `discount` of 1, an `epsilon` of 0.1, an
    /// `initial_value` of 0 and a seed of 0.
    pub fn new() -> Self {
        Self {
            settings: Settings::new(),
        }
    }

    /// How far each step moves a value towards what was just seen: above 0, and at most 1. A
    /// number, or a [`Schedule`] to change it while learning.
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: impl Into<Schedule>) -> Self {
        self.settings.learning_rate = learning_rate.into();
        self
    }

    /// How much a reward one step later is worth next to one now, from 0 to 1. At 1, only the
    /// total counts, not how soon it comes.
    #[must_use]
    pub fn with_discount(mut self, discount: f64) -> Self {
        self.settings.discount = discount;
        self
    }

    /// How often to take a random action while learning, to try what looks worse: from 0,
    /// never, to 1, always. A number, or a [`Schedule`] to change it while learning.
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: impl Into<Schedule>) -> Self {
        self.settings.epsilon = epsilon.into();
        self
    }

    /// What an action is taken to be worth before it is tried. Set above any return the
    /// environment can give, it makes every action look better than those already tried, so
    /// each gets tried.
    #[must_use]
    pub fn with_initial_value(mut self, initial_value: f64) -> Self {
        self.settings.initial_value = initial_value;
        self
    }

    /// How many episodes to learn from: at least 1.
    #[must_use]
    pub fn with_episodes(mut self, episodes: usize) -> Self {
        self.settings.episodes = episodes;
        self
    }

    /// The seed of the random actions. The same seed gives the same table, if the environment
    /// repeats itself too.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.settings.seed = seed;
        self
    }
}

impl Default for ExpectedSarsa {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for ExpectedSarsa
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    type Learned = QTable<E::State, E::Action>;

    fn learn(&self, environment: &mut E) -> Result<Self::Learned> {
        self.settings.learn(environment, Target::Expected)
    }
}
