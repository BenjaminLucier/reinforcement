use std::hash::Hash;

use crate::tabular::{Settings, Target};
use crate::{Agent, Environment, Learn, QTable, Result, Schedule};

/// Q-learning: learns the value of every state and action by acting, and from the best it
/// could do next.
///
/// Like [`Sarsa`](crate::Sarsa) it mostly takes the action it values most and sometimes a
/// random one. Unlike it, what it learns takes no account of those random actions: its values
/// are those of always taking the best action, so it finds the best way even while it explores
/// a lot. It keeps a table of every state it meets, so it is for environments with few enough
/// states to list.
///
/// The update, with its maths, and on-policy against off-policy learning:
/// [the book](https://benjaminlucier.github.io/reinforcement/sarsa-q-learning.html#on-policy-and-off-policy).
///
/// ```
/// use reinforcement::environments::TicTacToe;
/// use reinforcement::{Learn, QLearning, evaluate};
///
/// let mut game = TicTacToe::new();
/// let policy = QLearning::new().with_episodes(20_000).learn(&mut game)?;
///
/// // A win is worth 1, a draw 0 and a loss -1.
/// assert!(evaluate(&policy, &mut game, 1_000)?.mean_return > 0.8);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct QLearning {
    settings: Settings,
}

impl QLearning {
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

    /// How many episodes to learn from: at least 1. An [`Agent`] learns from as many as it is
    /// given, and only checks this.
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

    /// An [`Agent`] that learns as Q-learning does, a step at a time, from steps the caller takes:
    /// for when the caller owns the loop and there is no [`Environment`] to hand over.
    ///
    /// ```
    /// use reinforcement::{Policy, QLearning};
    ///
    /// // Two doors: the left one pays 1 and the right one nothing.
    /// let mut agent = QLearning::new().with_learning_rate(0.5).agent()?;
    /// for _ in 0..50 {
    ///     let door = agent.start("hall", &["left", "right"])?;
    ///     agent.terminate(if door == "left" { 1.0 } else { 0.0 })?;
    /// }
    /// assert_eq!(agent.table().act(&"hall", &["left", "right"]), Some(&"left"));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `InvalidParameter` for a bad setting, as [`learn`](Learn::learn) gives.
    pub fn agent<S, A>(&self) -> Result<Agent<S, A>>
    where
        S: Clone + Eq + Hash,
        A: Clone + Eq + Hash,
    {
        Agent::new(&self.settings, Target::Best)
    }
}

impl Default for QLearning {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for QLearning
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    type Learned = QTable<E::State, E::Action>;

    fn learn(&self, environment: &mut E) -> Result<Self::Learned> {
        self.settings.learn(environment, Target::Best)
    }
}
