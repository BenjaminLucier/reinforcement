use std::hash::Hash;

use crate::tabular::{Settings, drive};
use crate::{Agent, Environment, Learn, QTable, Result, Schedule};

/// Double Q-learning: learns as [`QLearning`](crate::QLearning) does, with two tables, each
/// learning from the other's value of the action it values most itself, so that it doesn't
/// overvalue actions whose rewards are noisy.
///
/// Q-learning learns from the highest value in the next state. Where values are estimates with
/// noise in them, the highest is more often one that came out too high than too low, so
/// Q-learning's values come out too high, and it can prefer a way that only looks good. This
/// keeps two tables. After each step a fair coin picks one of them to update; the action it
/// values most in the next state is picked by that table, and the value learned from is the
/// other table's value of that action. The two tables' errors are independent, so the choice
/// and the value don't share their luck.
///
/// It acts, with its random actions, on the mean of the two tables, and what it returns is that
/// mean: values on the scale of returns, to compare with what other learners or
/// [`ValueIteration`](crate::ValueIteration) give. Each table is updated about half as often as
/// Q-learning's one, so where there is no noise to mislead it, it learns more slowly per step. It
/// is van Hasselt's double Q-learning (2010), as in Sutton and Barto, section 6.7.
///
/// It keeps three tables of every state it meets, the two and their mean, so it is for
/// environments with few enough states to list. [`agent`](DoubleQLearning::agent) gives it to a
/// caller who owns the loop, a step at a time.
///
/// The maximization bias and the update, with their maths:
/// [the book](https://benjaminlucier.github.io/reinforcement/double-q-learning.html#the-maximization-bias).
///
/// ```
/// use reinforcement::environments::CliffWalking;
/// use reinforcement::{DoubleQLearning, Learn, evaluate};
///
/// // Half the actions random, so that both tables try every action often.
/// let mut cliff = CliffWalking::new();
/// let double = DoubleQLearning::new()
///     .with_learning_rate(0.5)
///     .with_epsilon(0.5)
///     .with_episodes(1_000);
/// let policy = double.learn(&mut cliff)?;
///
/// // The shortest way, along the cliff's edge: 13 steps.
/// assert_eq!(evaluate(&policy, &mut cliff, 1)?.mean_return, -13.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DoubleQLearning {
    settings: Settings,
}

impl DoubleQLearning {
    /// 10,000 episodes, a `learning_rate` of 0.1, a `discount` of 1, an `epsilon` of 0.1, an
    /// `initial_value` of 0 and a seed of 0.
    ///
    /// ```
    /// use reinforcement::DoubleQLearning;
    ///
    /// let defaults = DoubleQLearning::new()
    ///     .with_learning_rate(0.1)
    ///     .with_discount(1.0)
    ///     .with_epsilon(0.1)
    ///     .with_initial_value(0.0)
    ///     .with_episodes(10_000)
    ///     .with_seed(0);
    /// assert_eq!(DoubleQLearning::new(), defaults);
    /// assert_eq!(DoubleQLearning::default(), defaults);
    /// ```
    pub fn new() -> Self {
        Self {
            settings: Settings::new(),
        }
    }

    /// How far each update moves a value of the table it updates towards what was seen: above
    /// 0, and at most 1. A number, or a [`Schedule`] to change it while learning. By visits,
    /// each table counts its own updates: a value moves at 1 over the number of times that
    /// table has updated it.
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

    /// What an action is taken to be worth before it is tried, in both tables. Set above any
    /// return the environment can give, it makes every action look better than those already
    /// tried, so each gets tried.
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

    /// The seed of the random actions and of the coin that picks the table to update. The same
    /// seed gives the same table, if the environment repeats itself too.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.settings.seed = seed;
        self
    }

    /// An [`Agent`] that learns as double Q-learning does, from steps the caller takes one at a
    /// time: for when the caller owns the loop and there is no [`Environment`] to hand over.
    ///
    /// Each [`step`](Agent::step), [`terminate`](Agent::terminate) and
    /// [`truncate`](Agent::truncate) tosses the coin and updates one of the two tables. What
    /// [`table`](Agent::table) and [`into_table`](Agent::into_table) give is their mean.
    ///
    /// ```
    /// use reinforcement::DoubleQLearning;
    ///
    /// // A learning rate of a half, and one step that pays 2 and ends. Whichever table the
    /// // coin picks moves from 0 to 1, the other stays at 0, and their mean is a half.
    /// let mut agent = DoubleQLearning::new().with_learning_rate(0.5).agent()?;
    /// agent.start("a", &["go"])?;
    /// agent.terminate(2.0)?;
    /// assert_eq!(agent.table().value(&"a", &"go"), 0.5);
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
        Agent::double(&self.settings)
    }
}

impl Default for DoubleQLearning {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for DoubleQLearning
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

/// Double Q-learning's two tables, and how often each has updated each value, for a learning
/// rate that goes by visits. All empty for the other learners.
#[derive(Debug, Clone)]
pub(crate) struct Halves<S, A> {
    first: QTable<S, A>,
    second: QTable<S, A>,
    first_visits: QTable<S, A>,
    second_visits: QTable<S, A>,
}

/// One of the two tables, picked by the coin, as an update needs it.
pub(crate) struct Picked<'a, S, A> {
    /// The table to update, which also picks the best action ahead.
    pub(crate) learning: &'a mut QTable<S, A>,
    /// The other table, whose value of that action is learned from.
    pub(crate) other: &'a QTable<S, A>,
    /// How often the table to update has updated each value.
    pub(crate) visits: &'a mut QTable<S, A>,
}

impl<S, A> Halves<S, A>
where
    S: Clone + Eq + Hash,
    A: Clone + Eq + Hash,
{
    /// Two tables where everything is worth `initial`.
    pub(crate) fn new(initial: f64) -> Self {
        Self {
            first: QTable::new(initial),
            second: QTable::new(initial),
            first_visits: QTable::new(0.0),
            second_visits: QTable::new(0.0),
        }
    }

    /// The first table to update if `first`, otherwise the second.
    pub(crate) fn pick(&mut self, first: bool) -> Picked<'_, S, A> {
        if first {
            Picked {
                learning: &mut self.first,
                other: &self.second,
                visits: &mut self.first_visits,
            }
        } else {
            Picked {
                learning: &mut self.second,
                other: &self.first,
                visits: &mut self.second_visits,
            }
        }
    }

    /// The mean of the two tables' values of `action` in `state`. A value one table never
    /// updated is its initial value there. Halving each before adding is exact, short of
    /// numbers too small to be normal, so this is the sum halved, without overflowing first.
    pub(crate) fn mean(&self, state: &S, action: &A) -> f64 {
        0.5 * self.first.value(state, action) + 0.5 * self.second.value(state, action)
    }
}
