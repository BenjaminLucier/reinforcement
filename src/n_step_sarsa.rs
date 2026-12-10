use std::collections::VecDeque;
use std::hash::Hash;

use crate::random::Random;
use crate::tabular::{Settings, actions_in, choose, update};
use crate::{End, Environment, Learn, QTable, ReinforcementError, Result, Schedule};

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
/// to list.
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

    /// How many episodes to learn from: at least 1.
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
        let settings = &self.settings;
        settings.check()?;
        if self.steps == 0 {
            return Err(ReinforcementError::InvalidParameter {
                name: "steps",
                reason: "must be at least 1",
            });
        }
        let mut table = QTable::new(settings.initial_value);
        // How often each action was updated in each state, for a learning rate by visits.
        let mut visits = QTable::new(0.0);
        let mut random = Random::new(settings.seed);
        // The steps whose values are still to be updated, oldest first: the state, the action
        // taken there and the reward it got. Never more than `steps` of them.
        let mut waiting: VecDeque<(E::State, E::Action, f64)> = VecDeque::new();

        for episode in 0..settings.episodes {
            let epsilon = settings.epsilon.at(episode);
            waiting.clear();
            let mut state = environment.reset();
            let actions = actions_in(environment, &state)?;
            let mut action = choose(&table, &state, &actions, epsilon, &mut random);
            loop {
                let step = environment.step(&action);
                if !step.reward.is_finite() {
                    return Err(ReinforcementError::NonFiniteReward { value: step.reward });
                }
                waiting.push_back((state, action, step.reward));
                if step.end == Some(End::Terminated) {
                    // Nothing follows: each step still waiting learns from the rewards left.
                    while !waiting.is_empty() {
                        let seen = discounted(&waiting, settings.discount, None);
                        oldest(
                            &mut waiting,
                            &mut table,
                            &mut visits,
                            settings,
                            episode,
                            seen,
                        );
                    }
                    break;
                }
                // Chosen before any update, as `Sarsa` does, so that 1 step gives its table.
                let actions = actions_in(environment, &step.state)?;
                let next = choose(&table, &step.state, &actions, epsilon, &mut random);
                if waiting.len() == self.steps {
                    let ahead = table.value(&step.state, &next);
                    let seen = discounted(&waiting, settings.discount, Some(ahead));
                    oldest(
                        &mut waiting,
                        &mut table,
                        &mut visits,
                        settings,
                        episode,
                        seen,
                    );
                }
                if step.end.is_some() {
                    // Cut short: the episode could have gone on, so each step still waiting
                    // learns from the rewards up to the cut and the value of the action chosen
                    // where it stopped, as it stands at that update.
                    while !waiting.is_empty() {
                        let ahead = table.value(&step.state, &next);
                        let seen = discounted(&waiting, settings.discount, Some(ahead));
                        oldest(
                            &mut waiting,
                            &mut table,
                            &mut visits,
                            settings,
                            episode,
                            seen,
                        );
                    }
                    break;
                }
                state = step.state;
                action = next;
            }
        }
        Ok(table)
    }
}

/// The rewards of the `waiting` steps, each discounted once more than the one before, plus the
/// value `ahead` discounted once more again, if there is one. Worked back from the last reward,
/// so that with one step it is the reward plus the discount times `ahead`, as `Sarsa` has it.
/// `waiting` isn't empty.
fn discounted<S, A>(waiting: &VecDeque<(S, A, f64)>, discount: f64, ahead: Option<f64>) -> f64 {
    let mut total = ahead;
    for (_, _, reward) in waiting.iter().rev() {
        total = Some(match total {
            Some(after) => reward + discount * after,
            None => *reward,
        });
    }
    total.unwrap_or(0.0)
}

/// Takes the oldest waiting step and moves its value towards what was `seen`.
fn oldest<S, A>(
    waiting: &mut VecDeque<(S, A, f64)>,
    table: &mut QTable<S, A>,
    visits: &mut QTable<S, A>,
    settings: &Settings,
    episode: usize,
    seen: f64,
) where
    S: Clone + Eq + Hash,
    A: Clone + Eq + Hash,
{
    if let Some((state, action, _)) = waiting.pop_front() {
        let rate = settings.rate(visits, &state, &action, episode);
        update(table, &state, &action, rate, seen);
    }
}
