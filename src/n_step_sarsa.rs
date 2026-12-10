use std::hash::Hash;

use crate::tabular::{Settings, drive};
use crate::{Agent, Environment, Learn, QTable, Result, Schedule};

/// n-step SARSA: learns as [`Sarsa`](crate::Sarsa) does, but from the next n rewards before the
/// value of where it got to.
///
/// Each value moves towards the next n rewards plus the discounted value of the action taken n
/// steps later. With 1 step it is `Sarsa`, and gives the same table. With more, a reward reaches
/// the values of the steps before it sooner, and each value leans less on values still being
/// learned. Somewhere in between often learns fastest. It keeps only the last n steps, so long
/// episodes cost no more memory than short ones.
///
/// It keeps a table of every state it meets, so it is for environments with few enough states
/// to list. [`agent`](NStepSarsa::agent) gives it to a caller who owns the loop, a step at a
/// time.
///
/// ```
/// use reinforcement::environments::{CliffWalking, TimeLimit};
/// use reinforcement::{Environment, Learn, NStepSarsa, Policy};
///
/// let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
/// let policy = NStepSarsa::new().with_steps(4).with_episodes(2_000).learn(&mut cliff)?;
///
/// let start = cliff.reset();
/// let directions = cliff.actions(&start);
/// assert!(policy.act(&start, &directions).is_some());
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct NStepSarsa {
    settings: Settings,
    steps: usize,
}

impl NStepSarsa {
    /// 4 steps, 10,000 episodes, a `learning_rate` of 0.1, a `discount` of 1, an `epsilon` of
    /// 0.1, an `initial_value` of 0 and a seed of 0.
    ///
    /// ```
    /// use reinforcement::NStepSarsa;
    ///
    /// let defaults = NStepSarsa::new()
    ///     .with_steps(4)
    ///     .with_learning_rate(0.1)
    ///     .with_discount(1.0)
    ///     .with_epsilon(0.1)
    ///     .with_initial_value(0.0)
    ///     .with_episodes(10_000)
    ///     .with_seed(0);
    /// assert_eq!(NStepSarsa::new(), defaults);
    /// assert_eq!(NStepSarsa::default(), defaults);
    /// ```
    pub fn new() -> Self {
        Self {
            settings: Settings::new(),
            steps: 4,
        }
    }

    /// How many rewards each value learns from before it takes the value of where it got to:
    /// at least 1. With 1 it is [`Sarsa`](crate::Sarsa). With as many as an episode has steps,
    /// each value learns from everything that followed it, as
    /// [`MonteCarlo`](crate::MonteCarlo) does.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, NStepSarsa, Sarsa};
    ///
    /// let one = NStepSarsa::new().with_steps(1).learn(&mut RandomWalk::new())?;
    /// let sarsa = Sarsa::new().learn(&mut RandomWalk::new())?;
    /// assert_eq!(one.value(&3, &()), sarsa.value(&3, &()));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    /// How far each update moves a value towards what was seen: above 0, and at most 1. A
    /// number, or a [`Schedule`] to change it while learning. By visits, it counts the updates
    /// of the action in the state.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, NStepSarsa};
    ///
    /// let table = NStepSarsa::new().with_learning_rate(0.05).learn(&mut RandomWalk::new())?;
    ///
    /// // The middle of the walk is worth a half.
    /// assert!((table.value(&3, &()) - 0.5).abs() < 0.1);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: impl Into<Schedule>) -> Self {
        self.settings.learning_rate = learning_rate.into();
        self
    }

    /// How much a reward one step later is worth next to one now, from 0 to 1. At 1, only the
    /// total counts, not how soon it comes.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, NStepSarsa};
    ///
    /// // From the state next to the right end, a step right pays 1 at once.
    /// let table = NStepSarsa::new().with_discount(0.5).learn(&mut RandomWalk::new())?;
    /// assert!(table.value(&5, &()) < 5.0 / 6.0);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_discount(mut self, discount: f64) -> Self {
        self.settings.discount = discount;
        self
    }

    /// How often to take a random action while learning, to try what looks worse: from 0,
    /// never, to 1, always. A number, or a [`Schedule`] to change it while learning.
    ///
    /// ```
    /// use reinforcement::environments::TicTacToe;
    /// use reinforcement::{Learn, NStepSarsa, Schedule, evaluate};
    ///
    /// // Try a lot at first, and less and less over the first 10,000 games.
    /// let exploring = Schedule::Linear { from: 0.5, to: 0.01, episodes: 10_000 };
    /// let n_step = NStepSarsa::new().with_epsilon(exploring).with_episodes(20_000);
    ///
    /// let mut game = TicTacToe::new();
    /// let policy = n_step.learn(&mut game)?;
    /// assert!(evaluate(&policy, &mut game, 1_000)?.mean_return > 0.8);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: impl Into<Schedule>) -> Self {
        self.settings.epsilon = epsilon.into();
        self
    }

    /// What an action is taken to be worth before it is tried. Set above any return the
    /// environment can give, it makes every action look better than those already tried, so
    /// each gets tried.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, NStepSarsa};
    ///
    /// let mut walk = RandomWalk::new();
    /// let table = NStepSarsa::new().with_initial_value(2.0).with_episodes(10).learn(&mut walk)?;
    ///
    /// // A state never met is still worth 2.
    /// assert_eq!(table.value(&60, &()), 2.0);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_initial_value(mut self, initial_value: f64) -> Self {
        self.settings.initial_value = initial_value;
        self
    }

    /// How many episodes to learn from: at least 1. An [`Agent`] learns from as many as it is
    /// given, and only checks this.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, NStepSarsa};
    ///
    /// let table = NStepSarsa::new().with_episodes(1).learn(&mut RandomWalk::new())?;
    /// // One walk, starting in the middle, is met.
    /// assert!(table.n_states() >= 1);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_episodes(mut self, episodes: usize) -> Self {
        self.settings.episodes = episodes;
        self
    }

    /// The seed of the random actions. The same seed gives the same table, if the environment
    /// repeats itself too.
    ///
    /// ```
    /// use reinforcement::environments::TicTacToe;
    /// use reinforcement::{Environment, Learn, NStepSarsa};
    ///
    /// let learn = |seed| {
    ///     let mut game = TicTacToe::new();
    ///     let table = NStepSarsa::new().with_episodes(1_000).with_seed(seed).learn(&mut game)?;
    ///     Ok::<_, reinforcement::ReinforcementError>(table.value(&game.reset(), &4))
    /// };
    /// assert_eq!(learn(5)?, learn(5)?);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.settings.seed = seed;
        self
    }

    /// An [`Agent`] that learns as n-step SARSA does, from steps the caller takes one at a
    /// time: for when the caller owns the loop and there is no [`Environment`] to hand over.
    ///
    /// The value of a step is moved once n more rewards are known, so each
    /// [`step`](Agent::step) updates the value of the step n before it. Ending the episode with
    /// [`terminate`](Agent::terminate) or [`truncate`](Agent::truncate) learns from the steps
    /// still waiting, oldest first.
    ///
    /// ```
    /// use reinforcement::NStepSarsa;
    ///
    /// // Two steps, a discount of a half and a learning rate of 1, along a chain of three
    /// // states that pays 1, 2 and then 4 to finish.
    /// let n_step = NStepSarsa::new().with_steps(2).with_discount(0.5).with_learning_rate(1.0);
    /// let mut agent = n_step.agent()?;
    /// agent.start("a", &["on"])?;
    /// agent.step(1.0, "b", &["on"])?;
    /// // Two rewards are known only after the second step: "a" learns 1 + 2 / 2 + 0 / 4.
    /// agent.step(2.0, "c", &["on"])?;
    /// assert_eq!(agent.table().value(&"a", &"on"), 2.0);
    /// assert_eq!(agent.table().value(&"b", &"on"), 0.0);
    /// // The end: "b" learns 2 + 4 / 2, and "c" 4 alone.
    /// agent.terminate(4.0)?;
    /// assert_eq!(agent.table().value(&"b", &"on"), 4.0);
    /// assert_eq!(agent.table().value(&"c", &"on"), 4.0);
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
        Agent::n_step(&self.settings, self.steps)
    }
}

impl Default for NStepSarsa {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for NStepSarsa
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    type Learned = QTable<E::State, E::Action>;

    fn learn(&self, environment: &mut E) -> Result<Self::Learned> {
        drive(self.agent()?, environment, self.settings.episodes)
    }
}
