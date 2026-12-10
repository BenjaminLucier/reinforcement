use std::hash::Hash;

use crate::q_table::value_in;
use crate::random::Random;
use crate::tabular::{Settings, Target, choose, expected, update};
use crate::{QTable, ReinforcementError, Result};

/// A one-step learner driven a step at a time by its caller: [`Sarsa`](crate::Sarsa),
/// [`QLearning`](crate::QLearning) or [`ExpectedSarsa`](crate::ExpectedSarsa), with no
/// [`Environment`](crate::Environment) and no loop of its own.
///
/// It is for when something else owns the loop: a game engine's frame, a simulator that calls
/// out, a web service where the next state comes in a later request. Make one with `agent` on
/// the settings, then for each episode [`start`](Agent::start) it, [`step`](Agent::step) as
/// often as the episode goes on, and end it with [`terminate`](Agent::terminate) or
/// [`truncate`](Agent::truncate). Each call that needs an action returns it.
///
/// What it has learned is a [`QTable`], read at any time with [`table`](Agent::table). The table
/// is a [`Policy`](crate::Policy), so it acts on the best it knows without learning or exploring.
///
/// ```
/// use reinforcement::{Policy, Sarsa};
///
/// // A light that pays 1 for being switched on, and nothing for being left off.
/// let mut agent = Sarsa::new().with_learning_rate(0.5).agent()?;
/// for _ in 0..100 {
///     let action = agent.start("dark", &["on", "off"])?;
///     agent.terminate(if action == "on" { 1.0 } else { 0.0 })?;
/// }
/// assert_eq!(agent.table().act(&"dark", &["on", "off"]), Some(&"on"));
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Agent<S, A> {
    settings: Settings,
    target: Target,
    table: QTable<S, A>,
    /// How often each action was taken in each state, for a learning rate that goes by it.
    visits: QTable<S, A>,
    random: Random,
    /// How many episodes have ended: what the schedules count.
    episodes: usize,
    /// This episode's epsilon.
    epsilon: f64,
    /// The state the last action was taken in, and that action, while an episode is under way.
    last: Option<(S, A)>,
}

impl<S, A> Agent<S, A>
where
    S: Clone + Eq + Hash,
    A: Clone + Eq + Hash,
{
    /// An agent with checked settings, that has learned nothing yet.
    pub(crate) fn new(settings: &Settings, target: Target) -> Result<Self> {
        settings.check()?;
        Ok(Self {
            settings: settings.clone(),
            target,
            table: QTable::new(settings.initial_value),
            visits: QTable::new(0.0),
            random: Random::new(settings.seed),
            episodes: 0,
            epsilon: 0.0,
            last: None,
        })
    }

    /// Starts an episode in `state`, where `actions` can be taken, and returns the action to
    /// take: a random one epsilon of the time, and otherwise the one valued most.
    ///
    /// The agent keeps `state` until it learns what the action led to.
    ///
    /// ```
    /// use reinforcement::QLearning;
    ///
    /// let mut agent = QLearning::new().agent()?;
    /// let action = agent.start(0, &['a', 'b'])?;
    /// assert!(action == 'a' || action == 'b');
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `EpisodeUnderway` if the last episode hasn't ended, and `NoActions` if `actions` is
    /// empty. Either way nothing changes.
    pub fn start(&mut self, state: S, actions: &[A]) -> Result<A> {
        if self.last.is_some() {
            return Err(ReinforcementError::EpisodeUnderway);
        }
        if actions.is_empty() {
            return Err(ReinforcementError::NoActions);
        }
        self.epsilon = self.settings.epsilon.at(self.episodes);
        let action = choose(&self.table, &state, actions, self.epsilon, &mut self.random);
        self.last = Some((state, action.clone()));
        Ok(action)
    }

    /// Learns from what the last action led to, `reward` and `state`, where the episode goes
    /// on and `actions` can be taken, and returns the action to take there.
    ///
    /// ```
    /// use reinforcement::Sarsa;
    ///
    /// let mut agent = Sarsa::new().agent()?;
    /// let first = agent.start(0, &[1, -1])?;
    /// let second = agent.step(-1.0, first, &[1, -1])?;
    /// assert!(agent.is_in_episode());
    /// # let _ = second;
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `NoEpisode` if no episode was started, `NonFiniteReward` for a reward that is NaN or
    /// infinite, and `NoActions` if `actions` is empty. Either way nothing changes.
    pub fn step(&mut self, reward: f64, state: S, actions: &[A]) -> Result<A> {
        let next = self.advance(reward, &state, actions)?;
        self.last = Some((state, next.clone()));
        Ok(next)
    }

    /// Ends the episode on an ending of its own, a game won say: learns from the last action's
    /// `reward` alone, since nothing follows.
    ///
    /// ```
    /// use reinforcement::ExpectedSarsa;
    ///
    /// let mut agent = ExpectedSarsa::new().with_learning_rate(1.0).agent()?;
    /// let action = agent.start((), &["claim"])?;
    /// agent.terminate(5.0)?;
    /// assert_eq!(agent.table().value(&(), &action), 5.0);
    /// assert_eq!(agent.episodes(), 1);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `NoEpisode` if no episode was started, and `NonFiniteReward` for a reward that is NaN or
    /// infinite. Either way nothing changes.
    pub fn terminate(&mut self, reward: f64) -> Result<()> {
        self.check(reward)?;
        let Some((from, action)) = self.last.take() else {
            return Err(ReinforcementError::NoEpisode);
        };
        let rate = self
            .settings
            .rate(&mut self.visits, &from, &action, self.episodes);
        update(&mut self.table, &from, &action, rate, reward);
        self.episodes += 1;
        Ok(())
    }

    /// Ends the episode by cutting it short in `state`, where it could have gone on and
    /// `actions` could have been taken: learns from the last action's `reward` plus the value of
    /// `state`, as [`step`](Agent::step) would. No action is returned, and none is taken.
    ///
    /// ```
    /// use reinforcement::QLearning;
    ///
    /// // Cut short with a reward of 1 in a state already worth 3: 1 + 3, not 1.
    /// let mut agent = QLearning::new().with_learning_rate(1.0).with_initial_value(3.0).agent()?;
    /// let action = agent.start("here", &["go"])?;
    /// agent.truncate(1.0, &"there", &["go"])?;
    /// assert_eq!(agent.table().value(&"here", &action), 4.0);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `NoEpisode` if no episode was started, `NonFiniteReward` for a reward that is NaN or
    /// infinite, and `NoActions` if `actions` is empty. Either way nothing changes.
    pub fn truncate(&mut self, reward: f64, state: &S, actions: &[A]) -> Result<()> {
        // The next action is chosen and dropped, so that the random numbers stay those of
        // `learn`, which chooses it before it sees the episode is over.
        self.advance(reward, state, actions)?;
        self.episodes += 1;
        Ok(())
    }

    /// What has been learned so far. As a [`Policy`](crate::Policy) it takes the action valued
    /// most, with no exploring.
    ///
    /// ```
    /// use reinforcement::Sarsa;
    ///
    /// let agent = Sarsa::new().agent::<u8, char>()?;
    /// assert_eq!(agent.table().n_states(), 0);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn table(&self) -> &QTable<S, A> {
        &self.table
    }

    /// Finishes, and returns what has been learned. An episode under way is dropped, and its
    /// last action is not learned from.
    ///
    /// ```
    /// use reinforcement::Sarsa;
    ///
    /// let mut agent = Sarsa::new().with_learning_rate(1.0).agent()?;
    /// agent.start((), &[7])?;
    /// agent.terminate(2.0)?;
    /// assert_eq!(agent.into_table().value(&(), &7), 2.0);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn into_table(self) -> QTable<S, A> {
        self.table
    }

    /// How many episodes have ended. The schedules of epsilon and the learning rate count
    /// these: the first episode is episode 0.
    ///
    /// ```
    /// use reinforcement::Sarsa;
    ///
    /// let mut agent = Sarsa::new().agent()?;
    /// agent.start((), &[()])?;
    /// assert_eq!(agent.episodes(), 0);
    /// agent.terminate(0.0)?;
    /// assert_eq!(agent.episodes(), 1);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn episodes(&self) -> usize {
        self.episodes
    }

    /// Whether an episode was started and hasn't ended: whether to call `step` or `start`.
    ///
    /// ```
    /// use reinforcement::Sarsa;
    ///
    /// let mut agent = Sarsa::new().agent()?;
    /// assert!(!agent.is_in_episode());
    /// agent.start((), &[()])?;
    /// assert!(agent.is_in_episode());
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn is_in_episode(&self) -> bool {
        self.last.is_some()
    }

    /// Refuses a step with no episode under way, or a reward that isn't finite.
    fn check(&self, reward: f64) -> Result<()> {
        if self.last.is_none() {
            return Err(ReinforcementError::NoEpisode);
        }
        if !reward.is_finite() {
            return Err(ReinforcementError::NonFiniteReward { value: reward });
        }
        Ok(())
    }

    /// Learns from the last action's `reward` plus the target value of `state`, and chooses
    /// the next action there. The last action is taken out: `step` puts the next one in its
    /// place, and `truncate` leaves none.
    fn advance(&mut self, reward: f64, state: &S, actions: &[A]) -> Result<A> {
        self.check(reward)?;
        if actions.is_empty() {
            return Err(ReinforcementError::NoActions);
        }
        let Some((from, action)) = self.last.take() else {
            return Err(ReinforcementError::NoEpisode);
        };
        let rate = self
            .settings
            .rate(&mut self.visits, &from, &action, self.episodes);
        let ahead = match self.target {
            // SARSA learns from the action it goes on to take, so it has to choose first.
            Target::Taken => None,
            Target::Best => Some(highest(&self.table, state, actions)),
            Target::Expected => Some(expected(&self.table, state, actions, self.epsilon)),
        };
        let (table, random) = (&mut self.table, &mut self.random);
        let next = if let Some(ahead) = ahead {
            update(
                table,
                &from,
                &action,
                rate,
                reward + self.settings.discount * ahead,
            );
            // Chosen after the update, which matters when a step leads back to the state it
            // left.
            choose(table, state, actions, self.epsilon, random)
        } else {
            let next = choose(table, state, actions, self.epsilon, random);
            let seen = reward + self.settings.discount * table.value(state, &next);
            update(table, &from, &action, rate, seen);
            next
        };
        Ok(next)
    }
}

/// The value of the best of `actions` in `state`: what Q-learning learns from.
fn highest<S, A>(table: &QTable<S, A>, state: &S, actions: &[A]) -> f64
where
    S: Eq + Hash,
    A: Eq + Hash,
{
    let row = table.row(state);
    actions
        .iter()
        .map(|action| value_in(row, action, table.initial()))
        .fold(f64::NEG_INFINITY, f64::max)
}
