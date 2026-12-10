use std::hash::Hash;

use crate::q_table::value_in;
use crate::random::Random;
use crate::{Agent, End, Environment, QTable, ReinforcementError, Result, Schedule};

/// Which value of the next state a step learns from. It is the whole difference between the
/// tabular methods here.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Target {
    /// The action really taken next, random or not: SARSA.
    Taken,
    /// The best action there, whatever is taken: Q-learning.
    Best,
    /// The average over the actions that could be taken next, each counted as often as it
    /// would be chosen: expected SARSA.
    Expected,
}

/// The settings the tabular methods share. All but `MonteCarlo` learn through an [`Agent`],
/// with [`drive`]. `MonteCarlo` shares the settings and the helpers below, but has its own loop.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Settings {
    pub(crate) learning_rate: Schedule,
    pub(crate) discount: f64,
    pub(crate) epsilon: Schedule,
    pub(crate) initial_value: f64,
    pub(crate) episodes: usize,
    pub(crate) seed: u64,
}

impl Settings {
    /// 10,000 episodes, a `learning_rate` of 0.1, a `discount` of 1, an `epsilon` of 0.1, an
    /// `initial_value` of 0 and a seed of 0.
    pub(crate) fn new() -> Self {
        Self {
            learning_rate: Schedule::Constant(0.1),
            discount: 1.0,
            epsilon: Schedule::Constant(0.1),
            initial_value: 0.0,
            episodes: 10_000,
            seed: 0,
        }
    }

    pub(crate) fn check(&self) -> Result<()> {
        let invalid = |name, reason| Err(ReinforcementError::InvalidParameter { name, reason });
        self.learning_rate.check(
            "learning_rate",
            |rate| rate > 0.0 && rate <= 1.0,
            "must be above 0 and at most 1",
        )?;
        if !(0.0..=1.0).contains(&self.discount) {
            return invalid("discount", "must be from 0 to 1");
        }
        if self.epsilon == Schedule::InverseVisits {
            return invalid(
                "epsilon",
                "can't go by visits, which is for a learning rate",
            );
        }
        self.epsilon.check(
            "epsilon",
            |epsilon| (0.0..=1.0).contains(&epsilon),
            "must be from 0 to 1",
        )?;
        if !self.initial_value.is_finite() {
            return invalid("initial_value", "must be a finite number");
        }
        if self.episodes == 0 {
            return invalid("episodes", "must be at least 1");
        }
        Ok(())
    }

    /// Runs the episodes, moving the value of each action taken towards its reward plus the
    /// `target` value of the state it led to.
    pub(crate) fn learn<E>(
        &self,
        environment: &mut E,
        target: Target,
    ) -> Result<QTable<E::State, E::Action>>
    where
        E: Environment,
        E::State: Clone + Eq + Hash,
        E::Action: Clone + Eq + Hash,
    {
        drive(Agent::new(self, target)?, environment, self.episodes)
    }

    /// How far to move the value of `action` in `state` this time.
    pub(crate) fn rate<S, A>(
        &self,
        visits: &mut QTable<S, A>,
        state: &S,
        action: &A,
        episode: usize,
    ) -> f64
    where
        S: Clone + Eq + Hash,
        A: Clone + Eq + Hash,
    {
        if self.learning_rate == Schedule::InverseVisits {
            let taken = visits.value_mut(state, action);
            *taken += 1.0;
            1.0 / *taken
        } else {
            self.learning_rate.at(episode)
        }
    }
}

/// Runs `episodes` episodes of `environment`, telling `agent` each step: the loop a caller of
/// [`Agent`] would write. Returns what it learned.
pub(crate) fn drive<E>(
    mut agent: Agent<E::State, E::Action>,
    environment: &mut E,
    episodes: usize,
) -> Result<QTable<E::State, E::Action>>
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    for _ in 0..episodes {
        let state = environment.reset();
        let actions = environment.actions(&state);
        let mut action = agent.start(state, &actions)?;
        loop {
            let step = environment.step(&action);
            match step.end {
                Some(End::Terminated) => {
                    agent.terminate(step.reward)?;
                    break;
                }
                Some(End::Truncated) => {
                    // Learned from as if the episode went on from the state it stopped in.
                    let actions = environment.actions(&step.state);
                    agent.truncate(step.reward, &step.state, &actions)?;
                    break;
                }
                None => {
                    let actions = environment.actions(&step.state);
                    action = agent.step(step.reward, step.state, &actions)?;
                }
            }
        }
    }
    Ok(agent.into_table())
}

/// Moves the value of `action` in `state` towards what was just `seen`, as far as `rate` says.
pub(crate) fn update<S, A>(table: &mut QTable<S, A>, state: &S, action: &A, rate: f64, seen: f64)
where
    S: Clone + Eq + Hash,
    A: Clone + Eq + Hash,
{
    let value = table.value_mut(state, action);
    *value += rate * (seen - *value);
}

/// The value of `state` under the way actions are chosen while learning: a random action
/// `epsilon` of the time, and otherwise the one valued most. Tied actions have the same value,
/// so how a tie is settled doesn't change it. `actions` isn't empty.
pub(crate) fn expected<S, A>(table: &QTable<S, A>, state: &S, actions: &[A], epsilon: f64) -> f64
where
    S: Eq + Hash,
    A: Eq + Hash,
{
    let row = table.row(state);
    let (mut total, mut highest) = (0.0, f64::NEG_INFINITY);
    for action in actions {
        let value = value_in(row, action, table.initial_value());
        total += value;
        highest = highest.max(value);
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "a state has far fewer than 2^52 actions"
    )]
    let mean = total / actions.len() as f64;
    epsilon * mean + (1.0 - epsilon) * highest
}

/// The action to take in `state` while learning: a random one `epsilon` of the time, and
/// otherwise the one valued most, with ties settled at random. `actions` isn't empty.
pub(crate) fn choose<S, A>(
    table: &QTable<S, A>,
    state: &S,
    actions: &[A],
    epsilon: f64,
    random: &mut Random,
) -> A
where
    S: Eq + Hash,
    A: Clone + Eq + Hash,
{
    if random.unit() < epsilon {
        return actions[random.below(actions.len())].clone();
    }
    actions[greedy(table, state, actions, random)].clone()
}

/// Where in `actions` the one valued most in `state` is, with ties settled at random: a random
/// number is drawn at each action that ties the highest so far, and none if nothing ties.
/// `actions` isn't empty.
pub(crate) fn greedy<S, A>(
    table: &QTable<S, A>,
    state: &S,
    actions: &[A],
    random: &mut Random,
) -> usize
where
    S: Eq + Hash,
    A: Eq + Hash,
{
    let row = table.row(state);
    let (mut best, mut highest, mut tied) = (0, f64::NEG_INFINITY, 0);
    for (index, action) in actions.iter().enumerate() {
        let value = value_in(row, action, table.initial_value());
        if value > highest {
            (best, highest, tied) = (index, value, 1);
        } else if value >= highest {
            // Each of the tied actions ends up as likely as the others.
            tied += 1;
            if random.below(tied) == 0 {
                best = index;
            }
        }
    }
    best
}

/// The actions the environment lists for `state`, where the episode isn't over.
pub(crate) fn actions_in<E: Environment>(
    environment: &E,
    state: &E::State,
) -> Result<Vec<E::Action>> {
    let actions = environment.actions(state);
    if actions.is_empty() {
        Err(ReinforcementError::NoActions)
    } else {
        Ok(actions)
    }
}
