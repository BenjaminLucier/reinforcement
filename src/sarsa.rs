use std::hash::Hash;

use crate::tabular::{Settings, Target};
use crate::{Agent, Environment, Learn, QTable, Result, Schedule};

/// SARSA: learns the value of every state and action by acting, and from what it actually did
/// next.
///
/// It mostly takes the action it values most and sometimes a random one, and what it learns
/// allows for those random actions: it prefers the way that is still safe when it slips.
/// [`QLearning`](crate::QLearning) learns the best way instead. It
/// keeps a table of every state it meets, so it is for environments with few enough states to
/// list.
///
/// The update, with its maths, and why it keeps away from the cliff:
/// [the book](https://benjaminlucier.github.io/reinforcement/sarsa-q-learning.html#sarsa).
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
    settings: Settings,
}

impl Sarsa {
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

    /// An [`Agent`] that learns as SARSA does, a step at a time, from steps the caller takes:
    /// for when the caller owns the loop and there is no [`Environment`] to hand over.
    ///
    /// ```
    /// use reinforcement::{Policy, Sarsa};
    ///
    /// // Two doors: the left one pays 1 and the right one nothing.
    /// let mut agent = Sarsa::new().with_learning_rate(0.5).agent()?;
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
        Agent::new(&self.settings, Target::Taken)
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
        self.settings.learn(environment, Target::Taken)
    }
}
