use std::collections::VecDeque;
use std::hash::Hash;

use crate::double_q_learning::Halves;
use crate::dyna_q::Memory;
use crate::q_table::value_in;
use crate::random::Random;
use crate::tabular::{Settings, Target, choose, expected, greedy, update};
use crate::traces::{Trace, Traces};
use crate::{QTable, ReinforcementError, Result, Schedule};

/// A learner driven a step at a time by its caller: [`Sarsa`](crate::Sarsa),
/// [`QLearning`](crate::QLearning), [`ExpectedSarsa`](crate::ExpectedSarsa),
/// [`NStepSarsa`](crate::NStepSarsa), [`DynaQ`](crate::DynaQ),
/// [`SarsaLambda`](crate::SarsaLambda), [`QLambda`](crate::QLambda) or
/// [`DoubleQLearning`](crate::DoubleQLearning), with no [`Environment`](crate::Environment) and
/// no loop of its own.
///
/// It is for when something else owns the loop: a game engine's frame, a simulator that calls
/// out, a web service where the next state comes in a later request. Make one with `agent` on
/// the settings, then for each episode [`start`](Agent::start) it, [`step`](Agent::step) as
/// often as the episode goes on, and end it with [`terminate`](Agent::terminate) or
/// [`truncate`](Agent::truncate). Each call that needs an action returns it.
///
/// The one-step learners update the value of each action as soon as they are told what it led
/// to. [`NStepSarsa`](crate::NStepSarsa) waits for the next n rewards, so a step updates the
/// value of the action n steps before it, and the end of an episode updates those still
/// waiting. [`DynaQ`](crate::DynaQ) learns as Q-learning does from each step, remembers what
/// the step led to, and then replays steps it remembers. [`SarsaLambda`](crate::SarsaLambda)
/// and [`QLambda`](crate::QLambda) update, after each step, every action taken recently in the
/// episode, each by its eligibility trace. [`DoubleQLearning`](crate::DoubleQLearning) tosses
/// a coin at each update for which of its two tables to update.
///
/// What it has learned is a [`QTable`], read at any time with [`table`](Agent::table). The table
/// is a [`Policy`](crate::Policy), so it acts on the best it knows without learning or exploring.
/// For double Q-learning it is the mean of the two tables.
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
    rule: Rule,
    /// What has been learned. For double Q-learning, the mean of its two tables, kept up to date
    /// with them: only the value updated changes at each update.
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
    /// For n steps, the steps before the last whose values are still to be updated, oldest
    /// first: the state, the action taken there and the reward it got. Fewer than n of them.
    /// Always empty for one step.
    waiting: VecDeque<(S, A, f64)>,
    /// For Dyna-Q, what each action taken has led to, last time. Always empty otherwise.
    memory: Memory<S, A>,
    /// For SARSA(lambda) and Q(lambda), the eligibility traces of the episode under way.
    /// Always empty otherwise, and between episodes.
    traces: Traces<S, A>,
    /// For double Q-learning, its two tables. Always empty otherwise.
    halves: Halves<S, A>,
}

/// How an agent learns from the steps it is told of.
#[derive(Debug, Clone, Copy)]
enum Rule {
    /// From each step's reward and the `Target` value of the state it led to, at once.
    OneStep(Target),
    /// n-step SARSA: from the next n rewards and the value of the action taken n steps later,
    /// once they are known.
    NStep(usize),
    /// Dyna-Q: as Q-learning from each step, then this many updates replayed from memory.
    Dyna(usize),
    /// SARSA(lambda): as SARSA from each step, with the update shared among the actions taken
    /// recently by their traces.
    SarsaLambda(Trace),
    /// Watkins's Q(lambda): as Q-learning from each step, with the update shared among the
    /// actions taken recently by their traces, which are cut after an exploring action.
    QLambda(Trace),
    /// Double Q-learning: from each step, one of two tables, picked by a coin, towards the
    /// reward plus the other's value of the action it values most ahead.
    Double,
}

impl<S, A> Agent<S, A>
where
    S: Clone + Eq + Hash,
    A: Clone + Eq + Hash,
{
    /// A one-step agent with checked settings, that has learned nothing yet.
    pub(crate) fn new(settings: &Settings, target: Target) -> Result<Self> {
        settings.check()?;
        Ok(Self::with_rule(settings, Rule::OneStep(target)))
    }

    /// An n-step SARSA agent with checked settings, that has learned nothing yet.
    pub(crate) fn n_step(settings: &Settings, steps: usize) -> Result<Self> {
        settings.check()?;
        if steps == 0 {
            return Err(ReinforcementError::InvalidParameter {
                name: "steps",
                reason: "must be at least 1",
            });
        }
        Ok(Self::with_rule(settings, Rule::NStep(steps)))
    }

    /// A Dyna-Q agent with checked settings, that has learned nothing yet.
    pub(crate) fn dyna(settings: &Settings, planning_steps: usize) -> Result<Self> {
        settings.check()?;
        Ok(Self::with_rule(settings, Rule::Dyna(planning_steps)))
    }

    /// A SARSA(lambda) agent with checked settings, or with `watkins` a Q(lambda) one, that has
    /// learned nothing yet.
    pub(crate) fn lambda(settings: &Settings, trace: Trace, watkins: bool) -> Result<Self> {
        settings.check()?;
        if !(0.0..=1.0).contains(&trace.lambda) {
            return Err(ReinforcementError::InvalidParameter {
                name: "lambda",
                reason: "must be from 0 to 1",
            });
        }
        let rule = if watkins {
            Rule::QLambda(trace)
        } else {
            Rule::SarsaLambda(trace)
        };
        Ok(Self::with_rule(settings, rule))
    }

    /// A double Q-learning agent with checked settings, that has learned nothing yet.
    pub(crate) fn double(settings: &Settings) -> Result<Self> {
        settings.check()?;
        Ok(Self::with_rule(settings, Rule::Double))
    }

    /// An agent that has learned nothing yet, from settings already checked.
    fn with_rule(settings: &Settings, rule: Rule) -> Self {
        Self {
            settings: settings.clone(),
            rule,
            table: QTable::new(settings.initial_value),
            visits: QTable::new(0.0),
            random: Random::new(settings.seed),
            episodes: 0,
            epsilon: 0.0,
            last: None,
            waiting: VecDeque::new(),
            memory: Memory::new(),
            traces: Traces::new(),
            halves: Halves::new(settings.initial_value),
        }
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
    /// on and `actions` can be taken, and returns the action to take there. With n steps, the
    /// value updated is that of the action taken n steps back, once there have been n.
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
    /// `reward` alone, since nothing follows. With n steps, each step still waiting learns,
    /// oldest first, from the rewards after it and nothing more. Dyna-Q remembers that the
    /// action ended the episode, and then replays steps it remembers.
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
        if let Rule::NStep(_) = self.rule {
            // Nothing follows: each step still waiting learns from the rewards left after it.
            self.waiting.push_back((from, action, reward));
            while !self.waiting.is_empty() {
                let seen = discounted(&self.waiting, self.settings.discount, None);
                self.update_oldest(seen);
            }
        } else if let Rule::SarsaLambda(trace) | Rule::QLambda(trace) = self.rule {
            // Nothing follows, so the error is from the reward alone.
            self.update_traced(from, action, reward, trace);
            self.traces.clear();
        } else if let Rule::Double = self.rule {
            self.update_double(&from, &action, reward, None);
        } else {
            let rate = self
                .settings
                .rate(&mut self.visits, &from, &action, self.episodes);
            update(&mut self.table, &from, &action, rate, reward);
            if let Rule::Dyna(planning_steps) = self.rule {
                self.memory.remember(from, action, reward, None);
                self.plan(planning_steps);
            }
        }
        self.episodes += 1;
        Ok(())
    }

    /// Ends the episode by cutting it short in `state`, where it could have gone on and
    /// `actions` could have been taken: learns from the last action's `reward` plus the value of
    /// `state`, as [`step`](Agent::step) would. No action is returned, and none is taken. With
    /// n steps, each step still waiting learns, oldest first, from the rewards up to the cut
    /// plus the discounted value of the action chosen in `state`. Dyna-Q remembers the step as
    /// leading to `state`, where the episode could have gone on, as a step would be.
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
        let next = self.advance(reward, state, actions)?;
        // n steps: the episode could have gone on, so each step still waiting learns from the
        // rewards up to the cut and the value of that action, as it stands at its update.
        while !self.waiting.is_empty() {
            let ahead = self.table.value(state, &next);
            let seen = discounted(&self.waiting, self.settings.discount, Some(ahead));
            self.update_oldest(seen);
        }
        // Traces are of one episode.
        self.traces.clear();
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
    /// last action is not learned from, nor, for n-step SARSA, the steps still waiting for
    /// their n rewards. Eligibility traces are dropped with it.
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
        let (target, planning_steps) = match self.rule {
            Rule::OneStep(target) => (target, None),
            Rule::Dyna(planning_steps) => (Target::Best, Some(planning_steps)),
            Rule::NStep(steps) => {
                return Ok(self.advance_n_step(from, action, reward, state, actions, steps));
            }
            Rule::SarsaLambda(trace) => {
                return Ok(self.advance_sarsa_lambda(from, action, reward, state, actions, trace));
            }
            Rule::QLambda(trace) => {
                return Ok(self.advance_q_lambda(from, action, reward, state, actions, trace));
            }
            Rule::Double => {
                // Chosen after the update, as Q-learning does.
                self.update_double(&from, &action, reward, Some((state, actions)));
                return Ok(choose(
                    &self.table,
                    state,
                    actions,
                    self.epsilon,
                    &mut self.random,
                ));
            }
        };
        let rate = self
            .settings
            .rate(&mut self.visits, &from, &action, self.episodes);
        let ahead = match target {
            // SARSA learns from the action it goes on to take, so it has to choose first.
            Target::Taken => None,
            Target::Best => Some(highest(&self.table, state, actions)),
            Target::Expected => Some(expected(&self.table, state, actions, self.epsilon)),
        };
        let next = if let Some(ahead) = ahead {
            update(
                &mut self.table,
                &from,
                &action,
                rate,
                reward + self.settings.discount * ahead,
            );
            if let Some(planning_steps) = planning_steps {
                // As a truncated step is learned from: it leads to `state`, which could go on.
                let next = Some((state.clone(), actions.to_vec()));
                self.memory.remember(from, action, reward, next);
                self.plan(planning_steps);
            }
            // Chosen after the update, which matters when a step leads back to the state it
            // left. Dyna-Q's replayed updates count as part of it.
            choose(&self.table, state, actions, self.epsilon, &mut self.random)
        } else {
            let (table, random) = (&mut self.table, &mut self.random);
            let next = choose(table, state, actions, self.epsilon, random);
            let seen = reward + self.settings.discount * table.value(state, &next);
            update(table, &from, &action, rate, seen);
            next
        };
        Ok(next)
    }

    /// `advance` for n-step SARSA, once the call is known to be valid: adds the last step to
    /// those waiting, chooses the next action, and if n steps are waiting moves the value of the
    /// oldest towards their rewards plus the value of that action.
    fn advance_n_step(
        &mut self,
        from: S,
        action: A,
        reward: f64,
        state: &S,
        actions: &[A],
        steps: usize,
    ) -> A {
        self.waiting.push_back((from, action, reward));
        // Chosen before any update, as SARSA does, so that 1 step is SARSA bit for bit.
        let next = choose(&self.table, state, actions, self.epsilon, &mut self.random);
        if self.waiting.len() == steps {
            let ahead = self.table.value(state, &next);
            let seen = discounted(&self.waiting, self.settings.discount, Some(ahead));
            self.update_oldest(seen);
        }
        next
    }

    /// `advance` for SARSA(lambda), once the call is known to be valid: chooses the next action
    /// first, as SARSA does, updates every traced value from the reward plus the value of that
    /// action, and decays the traces.
    fn advance_sarsa_lambda(
        &mut self,
        from: S,
        action: A,
        reward: f64,
        state: &S,
        actions: &[A],
        trace: Trace,
    ) -> A {
        let next = choose(&self.table, state, actions, self.epsilon, &mut self.random);
        let seen = reward + self.settings.discount * self.table.value(state, &next);
        self.update_traced(from, action, seen, trace);
        self.traces.decay(self.settings.discount * trace.lambda);
        next
    }

    /// `advance` for Watkins's Q(lambda), once the call is known to be valid: updates every
    /// traced value from the reward plus the best value in `state`, then chooses the next action,
    /// as Q-learning does. The traces decay if that action is among the best there, and are cut
    /// if it is an exploring one: what follows it says nothing about acting at the best.
    fn advance_q_lambda(
        &mut self,
        from: S,
        action: A,
        reward: f64,
        state: &S,
        actions: &[A],
        trace: Trace,
    ) -> A {
        let seen = reward + self.settings.discount * highest(&self.table, state, actions);
        self.update_traced(from, action, seen, trace);
        let next = choose(&self.table, state, actions, self.epsilon, &mut self.random);
        // A random action that happens to be among the best counts as one of the best, as in the
        // book, so nothing is cut that needn't be.
        if self.table.value(state, &next) >= highest(&self.table, state, actions) {
            self.traces.decay(self.settings.discount * trace.lambda);
        } else {
            self.traces.clear();
        }
        next
    }

    /// Marks `action` in `from` as just taken and moves every traced value by its rate, the
    /// error between what was `seen` and the value of `action` in `from`, and its trace.
    ///
    /// The visit count of `action` in `from` goes up by one, as for a one-step update. By
    /// visits, each traced value moves at 1 over its own count; otherwise all at this episode's
    /// rate. With only that pair traced, at 1, it is the one-step update bit for bit.
    fn update_traced(&mut self, from: S, action: A, seen: f64, trace: Trace) {
        let rate = self
            .settings
            .rate(&mut self.visits, &from, &action, self.episodes);
        let error = seen - self.table.value(&from, &action);
        self.traces.visit(from, action, trace.accumulating);
        let by_visits = self.settings.learning_rate == Schedule::InverseVisits;
        let visits = &self.visits;
        self.traces.update(&mut self.table, error, |state, action| {
            if by_visits {
                1.0 / visits.value(state, action)
            } else {
                rate
            }
        });
    }

    /// Double Q-learning's update of `action` in `from`, which got `reward` and led to `next`, a
    /// state and the actions there, or ended the episode. A coin picks the table to update:
    /// the first on a draw of 0. If the episode goes on, that table picks the action it values
    /// most in the next state, ties settled at random as when choosing, and the value learned
    /// from is the reward plus the discounted value of that action in the other table. Then the
    /// mean of the two is written into the table the agent shows.
    ///
    /// The random numbers drawn: the coin, then one for each tie the pick meets.
    fn update_double(&mut self, from: &S, action: &A, reward: f64, next: Option<(&S, &[A])>) {
        let first = self.random.below(2) == 0;
        let picked = self.halves.pick(first);
        let seen = match next {
            Some((state, actions)) => {
                let best = &actions[greedy(picked.learning, state, actions, &mut self.random)];
                reward + self.settings.discount * picked.other.value(state, best)
            }
            None => reward,
        };
        let rate = self
            .settings
            .rate(picked.visits, from, action, self.episodes);
        update(picked.learning, from, action, rate, seen);
        *self.table.value_mut(from, action) = self.halves.mean(from, action);
    }

    /// Dyna-Q's planning: `planning_steps` Q-learning updates, each of a remembered step drawn
    /// at random, every one as likely as the others, learned from as if it had just happened
    /// again as it did last time.
    fn plan(&mut self, planning_steps: usize) {
        for _ in 0..planning_steps {
            let Some(step) = self.memory.draw(&mut self.random) else {
                return;
            };
            let seen = match &step.next {
                Some((next, actions)) => {
                    step.reward + self.settings.discount * highest(&self.table, next, actions)
                }
                None => step.reward,
            };
            let rate =
                self.settings
                    .rate(&mut self.visits, &step.state, &step.action, self.episodes);
            update(&mut self.table, &step.state, &step.action, rate, seen);
        }
    }

    /// Takes the oldest waiting step and moves its value towards what was `seen`.
    fn update_oldest(&mut self, seen: f64) {
        if let Some((state, action, _)) = self.waiting.pop_front() {
            let rate = self
                .settings
                .rate(&mut self.visits, &state, &action, self.episodes);
            update(&mut self.table, &state, &action, rate, seen);
        }
    }
}

/// The rewards of the `waiting` steps, each discounted once more than the one before, plus the
/// value `ahead` discounted once more again, if there is one. Worked back from the last reward,
/// so that with one step it is the reward plus the discount times `ahead`, as SARSA has it.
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

/// The value of the best of `actions` in `state`: what Q-learning learns from.
fn highest<S, A>(table: &QTable<S, A>, state: &S, actions: &[A]) -> f64
where
    S: Eq + Hash,
    A: Eq + Hash,
{
    let row = table.row(state);
    actions
        .iter()
        .map(|action| value_in(row, action, table.initial_value()))
        .fold(f64::NEG_INFINITY, f64::max)
}
