use std::hash::Hash;

use crate::tabular::{Settings, drive};
use crate::traces::Trace;
use crate::{Agent, Environment, Learn, QTable, Result, Schedule};

/// Watkins's Q(lambda): learns as [`QLearning`](crate::QLearning) does, and passes each step's
/// update back to the actions taken before it in the episode, by their eligibility traces, as
/// long as those actions were the best it knew.
///
/// Each action taken gets a trace, set to 1 when it is taken. After each step the error, the
/// reward plus the best value in the next state less the value of the last action, moves every
/// traced value by the learning rate times the error times its trace. Then, if the next action
/// is among the best in its state, every trace is multiplied by the discount times lambda. If it
/// is an exploring action, every trace is cut to 0: what follows a random action says nothing
/// about the value of acting at the best, which is what Q-learning learns. With a lambda of 0 it
/// is `QLearning`, and gives the same table bit for bit.
///
/// The cut means that the more it explores, the shorter its traces last.
/// [`SarsaLambda`](crate::SarsaLambda) never cuts, and learns the values of acting with its
/// random actions instead. It is Sutton and Barto's tabular Watkins's Q(lambda), with the traces
/// of the backward view. It keeps a table of every state it meets, so it is for environments
/// with few enough states to list.
/// [`agent`](QLambda::agent) gives it to a caller who owns the loop, a step at a time.
///
/// The traces and the cut, with their maths:
/// [the book](https://benjaminlucier.github.io/reinforcement/eligibility-traces.html).
///
/// ```
/// use reinforcement::environments::{TimeLimit, WindyGridworld};
/// use reinforcement::{Learn, QLambda, evaluate};
///
/// let mut windy = TimeLimit::new(WindyGridworld::new(), 1_000);
/// let lambda = QLambda::new().with_lambda(0.9).with_learning_rate(0.5).with_episodes(200);
/// let policy = lambda.learn(&mut windy)?;
///
/// // Through the wind to the goal, under the limit.
/// assert!(evaluate(&policy, &mut windy, 1)?.mean_return > -1_000.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct QLambda {
    settings: Settings,
    trace: Trace,
}

impl QLambda {
    /// A lambda of 0.9, replacing traces, 10,000 episodes, a `learning_rate` of 0.1, a
    /// `discount` of 1, an `epsilon` of 0.1, an `initial_value` of 0 and a seed of 0.
    ///
    /// ```
    /// use reinforcement::QLambda;
    ///
    /// let defaults = QLambda::new()
    ///     .with_lambda(0.9)
    ///     .with_accumulating_traces(false)
    ///     .with_learning_rate(0.1)
    ///     .with_discount(1.0)
    ///     .with_epsilon(0.1)
    ///     .with_initial_value(0.0)
    ///     .with_episodes(10_000)
    ///     .with_seed(0);
    /// assert_eq!(QLambda::new(), defaults);
    /// assert_eq!(QLambda::default(), defaults);
    /// ```
    pub fn new() -> Self {
        Self {
            settings: Settings::new(),
            trace: Trace::new(),
        }
    }

    /// How slowly a trace fades, on top of the discount: from 0 to 1. Each step multiplies every
    /// trace by the discount times lambda. With 0 only the last action is updated, which is
    /// [`QLearning`](crate::QLearning), bit for bit. Nearer 1, a reward reaches further back.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, QLambda, QLearning};
    ///
    /// let none = QLambda::new().with_lambda(0.0).learn(&mut RandomWalk::new())?;
    /// let q_learning = QLearning::new().learn(&mut RandomWalk::new())?;
    /// assert_eq!(none.value(&3, &()), q_learning.value(&3, &()));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_lambda(mut self, lambda: f64) -> Self {
        self.trace.lambda = lambda;
        self
    }

    /// Whether taking an action adds 1 to its trace, rather than setting it to 1, the default.
    /// They differ only when an episode takes an action again in a state before its trace has
    /// faded. Accumulating traces can then grow above 1 and move a value further than the error,
    /// which on a long loop makes learning unsteady; replacing traces can't.
    ///
    /// ```
    /// use reinforcement::QLambda;
    ///
    /// // The same action in the same state twice, then an ending worth 1, with a learning rate
    /// // of a half. Replacing: the trace is 1, and the value moves to 0.5. Accumulating: the
    /// // trace is 1 + 1, and the value moves all the way to 1.
    /// for (accumulating, learned) in [(false, 0.5), (true, 1.0)] {
    ///     let lambda = QLambda::new()
    ///         .with_lambda(1.0)
    ///         .with_learning_rate(0.5)
    ///         .with_accumulating_traces(accumulating);
    ///     let mut agent = lambda.agent()?;
    ///     agent.start("loop", &["stay"])?;
    ///     agent.step(0.0, "loop", &["stay"])?;
    ///     agent.terminate(1.0)?;
    ///     assert_eq!(agent.table().value(&"loop", &"stay"), learned);
    /// }
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_accumulating_traces(mut self, accumulating: bool) -> Self {
        self.trace.accumulating = accumulating;
        self
    }

    /// How far each update moves a value towards what was seen, before its trace: above 0, and
    /// at most 1. A number, or a [`Schedule`] to change it while learning. By visits, each
    /// value moves at 1 over the number of times its action was taken in its state.
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: impl Into<Schedule>) -> Self {
        self.settings.learning_rate = learning_rate.into();
        self
    }

    /// How much a reward one step later is worth next to one now, from 0 to 1. At 1, only the
    /// total counts, not how soon it comes. Traces fade by it too.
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

    /// An [`Agent`] that learns as Q(lambda) does, from steps the caller takes one at a
    /// time: for when the caller owns the loop and there is no [`Environment`] to hand over.
    ///
    /// Each [`step`](Agent::step), [`terminate`](Agent::terminate) and
    /// [`truncate`](Agent::truncate) updates every action traced in the episode. The traces are
    /// cut after an exploring action, and dropped when the episode ends.
    ///
    /// ```
    /// use reinforcement::QLambda;
    ///
    /// // A lambda of 1, a learning rate of a half and no discount, along a chain from "a" to "b"
    /// // that pays nothing, then 1 to finish.
    /// let mut agent = QLambda::new().with_lambda(1.0).with_learning_rate(0.5).agent()?;
    /// agent.start("a", &["on"])?;
    /// agent.step(0.0, "b", &["on"])?;
    /// // The ending's error is 1, and "a" still has a trace of 1: both move half way.
    /// agent.terminate(1.0)?;
    /// assert_eq!(agent.table().value(&"a", &"on"), 0.5);
    /// assert_eq!(agent.table().value(&"b", &"on"), 0.5);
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
        Agent::lambda(&self.settings, self.trace, true)
    }
}

impl Default for QLambda {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for QLambda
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
