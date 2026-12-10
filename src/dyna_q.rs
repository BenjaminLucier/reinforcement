use std::collections::HashMap;
use std::hash::Hash;

use crate::random::Random;
use crate::tabular::{Settings, drive};
use crate::{Agent, Environment, Learn, QTable, Result, Schedule};

/// Dyna-Q: learns as [`QLearning`](crate::QLearning) does from each step it takes, and also
/// remembers what each step led to, then replays steps it remembers to learn more from them.
///
/// After each real step it updates the value of the action taken, as Q-learning does. Then it
/// remembers, for that action in that state, the reward it got and where it led, replacing what
/// it remembered before. Then it makes a number of planning updates: each draws one of the
/// state-action pairs it remembers, every one as likely as the others, and updates its value as
/// Q-learning would if the step had just happened again, the same way as last time. Each real
/// step is so worth several updates, which is what makes it learn in fewer episodes.
///
/// What it plans from is learned by acting, so it needs no [`Model`](crate::Model). That is the
/// difference from [`ValueIteration`](crate::ValueIteration) and
/// [`PolicyIteration`](crate::PolicyIteration), which plan from a model that is given and
/// never act. It is Sutton and Barto's tabular Dyna-Q, section 8.2, and like it assumes an
/// environment where an action in a state always leads to the same place: it remembers only the
/// last outcome.
///
/// It keeps a table of every state it meets, and a memory of every state and action, so it is
/// for environments with few enough states to list. [`agent`](DynaQ::agent) gives it to a caller
/// who owns the loop, a step at a time.
///
/// ```
/// use reinforcement::environments::{CliffWalking, TimeLimit};
/// use reinforcement::{DynaQ, Learn, evaluate};
///
/// // 30 episodes are enough with 10 planning updates after each step.
/// let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
/// let dyna = DynaQ::new().with_planning_steps(10).with_learning_rate(0.5).with_episodes(30);
/// let policy = dyna.learn(&mut cliff)?;
///
/// // The shortest way, along the cliff's edge: 13 steps.
/// assert_eq!(evaluate(&policy, &mut cliff, 1)?.mean_return, -13.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DynaQ {
    settings: Settings,
    planning_steps: usize,
}

impl DynaQ {
    /// 5 planning steps, 10,000 episodes, a `learning_rate` of 0.1, a `discount` of 1, an
    /// `epsilon` of 0.1, an `initial_value` of 0 and a seed of 0.
    ///
    /// ```
    /// use reinforcement::DynaQ;
    ///
    /// let defaults = DynaQ::new()
    ///     .with_planning_steps(5)
    ///     .with_learning_rate(0.1)
    ///     .with_discount(1.0)
    ///     .with_epsilon(0.1)
    ///     .with_initial_value(0.0)
    ///     .with_episodes(10_000)
    ///     .with_seed(0);
    /// assert_eq!(DynaQ::new(), defaults);
    /// assert_eq!(DynaQ::default(), defaults);
    /// ```
    pub fn new() -> Self {
        Self {
            settings: Settings::new(),
            planning_steps: 5,
        }
    }

    /// How many planning updates follow each real step: any number. With 0 it is
    /// [`QLearning`](crate::QLearning), and gives the same table bit for bit. Each one costs
    /// about as much as a real step's update, without a step of the environment.
    ///
    /// ```
    /// use reinforcement::environments::CliffWalking;
    /// use reinforcement::{DynaQ, Learn, QLearning};
    ///
    /// let none = DynaQ::new().with_planning_steps(0).with_episodes(100);
    /// let q_learning = QLearning::new().with_episodes(100);
    /// let (start, up) = (CliffWalking::START, reinforcement::environments::Direction::Up);
    /// assert_eq!(
    ///     none.learn(&mut CliffWalking::new())?.value(&start, &up),
    ///     q_learning.learn(&mut CliffWalking::new())?.value(&start, &up),
    /// );
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_planning_steps(mut self, planning_steps: usize) -> Self {
        self.planning_steps = planning_steps;
        self
    }

    /// How far each update, real or planned, moves a value towards what was seen: above 0,
    /// and at most 1. A number, or a [`Schedule`] to change it while learning. By visits, it
    /// counts the updates of the action in the state, planned ones included.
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
    /// never, to 1, always. A number, or a [`Schedule`] to change it while learning. Planning
    /// takes no actions, so it doesn't use it.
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

    /// The seed of the random actions and of which remembered steps are replayed. The same
    /// seed gives the same table, if the environment repeats itself too.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.settings.seed = seed;
        self
    }

    /// An [`Agent`] that learns as Dyna-Q does, from steps the caller takes one at a time: for
    /// when the caller owns the loop and there is no [`Environment`] to hand over.
    ///
    /// Each [`step`](Agent::step), [`terminate`](Agent::terminate) and
    /// [`truncate`](Agent::truncate) learns from the step as Q-learning does, remembers it, and
    /// then makes the planning updates before it returns.
    ///
    /// ```
    /// use reinforcement::DynaQ;
    ///
    /// // A learning rate of a half and 3 planning steps. One step from "a" to "b" pays 1.
    /// let dyna = DynaQ::new().with_planning_steps(3).with_learning_rate(0.5);
    /// let mut agent = dyna.agent()?;
    /// agent.start("a", &["go"])?;
    /// agent.step(1.0, "b", &["go"])?;
    /// // The real update takes it from 0 to 0.5. It is the only step remembered, so each
    /// // planning update replays it: 0.75, 0.875, 0.9375.
    /// assert_eq!(agent.table().value(&"a", &"go"), 0.9375);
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
        Agent::dyna(&self.settings, self.planning_steps)
    }
}

impl Default for DynaQ {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for DynaQ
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

/// One step remembered: the last time `action` was taken in `state`.
#[derive(Debug, Clone)]
pub(crate) struct Remembered<S, A> {
    pub(crate) state: S,
    pub(crate) action: A,
    pub(crate) reward: f64,
    /// Where it led: the state and the actions that could be taken there, or `None` if the
    /// step ended the episode.
    pub(crate) next: Option<(S, Vec<A>)>,
}

/// Dyna-Q's learned model: for each state and action taken, the reward and where it led the last
/// time. Kept in the order first taken, so that which one is drawn doesn't depend on how a
/// `HashMap` orders its keys.
#[derive(Debug, Clone)]
pub(crate) struct Memory<S, A> {
    /// What each state and action led to, in the order first taken.
    steps: Vec<Remembered<S, A>>,
    /// Where each state and action is in `steps`.
    index: HashMap<(S, A), usize>,
}

impl<S, A> Memory<S, A>
where
    S: Clone + Eq + Hash,
    A: Clone + Eq + Hash,
{
    pub(crate) fn new() -> Self {
        Self {
            steps: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// Remembers that `action` in `state` got `reward` and led to `next`, in place of what it
    /// led to before.
    pub(crate) fn remember(&mut self, state: S, action: A, reward: f64, next: Option<(S, Vec<A>)>) {
        let key = (state, action);
        if let Some(&at) = self.index.get(&key) {
            let remembered = &mut self.steps[at];
            (remembered.reward, remembered.next) = (reward, next);
        } else {
            let (state, action) = key.clone();
            self.index.insert(key, self.steps.len());
            self.steps.push(Remembered {
                state,
                action,
                reward,
                next,
            });
        }
    }

    /// One remembered step, each as likely as the others. `None` if nothing is remembered yet.
    /// Draws a random number only if something is.
    pub(crate) fn draw(&self, random: &mut Random) -> Option<&Remembered<S, A>> {
        if self.steps.is_empty() {
            return None;
        }
        Some(&self.steps[random.below(self.steps.len())])
    }
}
