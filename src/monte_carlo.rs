use std::collections::HashMap;
use std::hash::Hash;

use crate::random::Random;
use crate::tabular::{Settings, actions_in, choose, update};
use crate::{Environment, Learn, QTable, ReinforcementError, Result, Schedule};

/// Monte Carlo control: plays a whole episode, then moves the value of each action it took
/// towards the return that followed.
///
/// It acts as [`Sarsa`](crate::Sarsa) does, mostly taking the action it values most and
/// sometimes a random one, so it too learns the values of acting with those random actions. It
/// learns nothing until an episode is over, and then from what really came after each action,
/// not from the values of the states it led to. By default each value is the plain average of
/// those returns. It keeps a table of every state it meets, so it is for environments with few
/// enough states to list.
///
/// Every episode must end, or learning never returns: wrap an environment that could go on
/// forever in a [`TimeLimit`](crate::environments::TimeLimit). An episode cut short is learned
/// from as far as it went, so its returns are short of what they would have been.
///
/// ```
/// use reinforcement::environments::Blackjack;
/// use reinforcement::{Learn, MonteCarlo, evaluate};
///
/// let policy = MonteCarlo::new().with_episodes(50_000).learn(&mut Blackjack::new())?;
///
/// // A win is worth 1, a draw 0 and a loss -1. The dealer has the edge.
/// let report = evaluate(&policy, &mut Blackjack::new().with_seed(1), 10_000)?;
/// assert!(report.mean_return > -0.2);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarlo {
    settings: Settings,
    every_visit: bool,
}

impl MonteCarlo {
    /// 10,000 episodes, a `learning_rate` by visits, a `discount` of 1, an `epsilon` of 0.1, an
    /// `initial_value` of 0, a seed of 0, and first visits only.
    ///
    /// ```
    /// use reinforcement::{MonteCarlo, Schedule};
    ///
    /// let defaults = MonteCarlo::new()
    ///     .with_learning_rate(Schedule::InverseVisits)
    ///     .with_discount(1.0)
    ///     .with_epsilon(0.1)
    ///     .with_initial_value(0.0)
    ///     .with_episodes(10_000)
    ///     .with_seed(0)
    ///     .with_every_visit(false);
    /// assert_eq!(MonteCarlo::new(), defaults);
    /// assert_eq!(MonteCarlo::default(), defaults);
    /// ```
    pub fn new() -> Self {
        Self {
            settings: Settings {
                learning_rate: Schedule::InverseVisits,
                ..Settings::new()
            },
            every_visit: false,
        }
    }

    /// How far each return moves a value: above 0, and at most 1. A number, or a [`Schedule`]
    /// to change it while learning. By visits, the default, each value is the plain average of
    /// the returns seen after it. A number such as 0.1 weighs recent returns more, which suits
    /// values that move as the policy improves.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, MonteCarlo};
    ///
    /// let table = MonteCarlo::new().with_learning_rate(0.01).learn(&mut RandomWalk::new())?;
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
    /// use reinforcement::{Learn, MonteCarlo};
    ///
    /// // From the state next to the right end, a step right pays 1 at once.
    /// let table = MonteCarlo::new().with_discount(0.5).learn(&mut RandomWalk::new())?;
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
    /// use reinforcement::{Learn, MonteCarlo, Schedule, evaluate};
    ///
    /// // Try a lot at first, and less and less over the first 10,000 games.
    /// let exploring = Schedule::Linear { from: 0.5, to: 0.05, episodes: 10_000 };
    /// let monte_carlo = MonteCarlo::new().with_epsilon(exploring).with_episodes(20_000);
    ///
    /// let mut game = TicTacToe::new();
    /// let policy = monte_carlo.learn(&mut game)?;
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
    /// each gets tried. With a learning rate by visits, the first return replaces it.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, MonteCarlo};
    ///
    /// let mut walk = RandomWalk::new();
    /// let table = MonteCarlo::new().with_initial_value(2.0).with_episodes(10).learn(&mut walk)?;
    ///
    /// // The middle was met, and is worth what followed it. A state never met is still worth 2.
    /// assert!(table.value(&3, &()) <= 1.0);
    /// assert_eq!(table.value(&60, &()), 2.0);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_initial_value(mut self, initial_value: f64) -> Self {
        self.settings.initial_value = initial_value;
        self
    }

    /// How many episodes to learn from: at least 1.
    ///
    /// ```
    /// use reinforcement::environments::RandomWalk;
    /// use reinforcement::{Learn, MonteCarlo};
    ///
    /// // A single walk starts in the middle and passes through it at least once.
    /// let table = MonteCarlo::new().with_episodes(1).learn(&mut RandomWalk::new())?;
    /// let middle = table.value(&3, &());
    /// assert!(middle == 0.0 || middle == 1.0);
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
    /// use reinforcement::{Environment, Learn, MonteCarlo};
    ///
    /// let learn = |seed| {
    ///     let mut game = TicTacToe::new();
    ///     let table = MonteCarlo::new().with_episodes(1_000).with_seed(seed).learn(&mut game)?;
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

    /// Whether to learn from every time an action is taken in a state during an episode, or
    /// only from the first, the default. They differ only when an episode comes back to an
    /// action it already took there. Both come to the true values given enough episodes.
    ///
    /// ```
    /// use reinforcement::environments::{TimeLimit, WindyGridworld};
    /// use reinforcement::{Learn, MonteCarlo};
    ///
    /// let mut windy = TimeLimit::new(WindyGridworld::new(), 1_000);
    /// let table = MonteCarlo::new()
    ///     .with_every_visit(true)
    ///     .with_episodes(100)
    ///     .learn(&mut windy)?;
    /// assert!(table.n_states() > 1);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    #[must_use]
    pub fn with_every_visit(mut self, every_visit: bool) -> Self {
        self.every_visit = every_visit;
        self
    }
}

impl Default for MonteCarlo {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Learn<E> for MonteCarlo
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    type Learned = QTable<E::State, E::Action>;

    fn learn(&self, environment: &mut E) -> Result<Self::Learned> {
        let settings = &self.settings;
        settings.check()?;
        let mut table = QTable::new(settings.initial_value);
        // How often each action was learned from in each state, for a learning rate by visits.
        let mut visits = QTable::new(0.0);
        let mut random = Random::new(settings.seed);
        let mut taken: Vec<(E::State, E::Action, f64)> = Vec::new();

        for episode in 0..settings.episodes {
            let epsilon = settings.epsilon.at(episode);
            taken.clear();
            let mut state = environment.reset();
            loop {
                let actions = actions_in(environment, &state)?;
                let action = choose(&table, &state, &actions, epsilon, &mut random);
                let step = environment.step(&action);
                if !step.reward.is_finite() {
                    return Err(ReinforcementError::NonFiniteReward { value: step.reward });
                }
                taken.push((state, action, step.reward));
                // Either way it ends, the return is what came before it. After a cut-off that
                // is short of what would have come.
                if step.end.is_some() {
                    break;
                }
                state = step.state;
            }

            // Where in the episode each action was first taken in each state. Only looked up,
            // so the map's order never matters.
            let mut first = HashMap::new();
            if !self.every_visit {
                for (index, (state, action, _)) in taken.iter().enumerate() {
                    first.entry((state, action)).or_insert(index);
                }
            }
            let mut ahead = 0.0;
            for (index, (state, action, reward)) in taken.iter().enumerate().rev() {
                ahead = reward + settings.discount * ahead;
                if self.every_visit || first.get(&(state, action)) == Some(&index) {
                    let rate = settings.rate(&mut visits, state, action, episode);
                    update(&mut table, state, action, rate, ahead);
                }
            }
        }
        Ok(table)
    }
}
