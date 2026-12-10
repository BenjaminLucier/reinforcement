use std::hash::Hash;

use crate::q_table::value_in;
use crate::random::Random;
use crate::{End, Environment, QTable, ReinforcementError, Result};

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

/// The settings the tabular methods share, and the loop that learns from them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Settings {
    pub(crate) learning_rate: f64,
    pub(crate) discount: f64,
    pub(crate) epsilon: f64,
    pub(crate) episodes: usize,
    pub(crate) seed: u64,
}

impl Settings {
    /// 10,000 episodes, a `learning_rate` of 0.1, a `discount` of 1, an `epsilon` of 0.1 and a
    /// seed of 0.
    pub(crate) fn new() -> Self {
        Self {
            learning_rate: 0.1,
            discount: 1.0,
            epsilon: 0.1,
            episodes: 10_000,
            seed: 0,
        }
    }

    fn check(&self) -> Result<()> {
        let invalid = |name, reason| Err(ReinforcementError::InvalidParameter { name, reason });
        if !(self.learning_rate > 0.0 && self.learning_rate <= 1.0) {
            return invalid("learning_rate", "must be above 0 and at most 1");
        }
        if !(0.0..=1.0).contains(&self.discount) {
            return invalid("discount", "must be from 0 to 1");
        }
        if !(0.0..=1.0).contains(&self.epsilon) {
            return invalid("epsilon", "must be from 0 to 1");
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
        self.check()?;
        let mut table = QTable::new();
        let mut random = Random::new(self.seed);

        for _ in 0..self.episodes {
            let mut state = environment.reset();
            let actions = actions_in(environment, &state)?;
            let mut action = self.choose(&table, &state, &actions, &mut random);
            loop {
                let step = environment.step(&action);
                if !step.reward.is_finite() {
                    return Err(ReinforcementError::NonFiniteReward { value: step.reward });
                }
                if step.end == Some(End::Terminated) {
                    let value = table.value_mut(&state, &action);
                    *value += self.learning_rate * (step.reward - *value);
                    break;
                }
                let actions = actions_in(environment, &step.state)?;
                let next = match target {
                    Target::Taken => {
                        let next = self.choose(&table, &step.state, &actions, &mut random);
                        let ahead = table.value(&step.state, &next);
                        self.update(&mut table, &state, &action, step.reward, ahead);
                        next
                    }
                    Target::Best => {
                        let row = table.row(&step.state);
                        let ahead = actions
                            .iter()
                            .map(|action| value_in(row, action))
                            .fold(f64::NEG_INFINITY, f64::max);
                        self.update(&mut table, &state, &action, step.reward, ahead);
                        // Chosen after the update, which matters when a step leads back to the
                        // state it left.
                        self.choose(&table, &step.state, &actions, &mut random)
                    }
                    Target::Expected => {
                        let ahead = self.expected(&table, &step.state, &actions);
                        self.update(&mut table, &state, &action, step.reward, ahead);
                        self.choose(&table, &step.state, &actions, &mut random)
                    }
                };
                if step.end.is_some() {
                    // Cut short: the step has learned from the state it stopped in, as it
                    // would have had the episode gone on.
                    break;
                }
                state = step.state;
                action = next;
            }
        }
        Ok(table)
    }

    /// Moves the value of `action` in `state` towards `reward` plus what lies `ahead`.
    fn update<S, A>(&self, table: &mut QTable<S, A>, state: &S, action: &A, reward: f64, ahead: f64)
    where
        S: Clone + Eq + Hash,
        A: Clone + Eq + Hash,
    {
        let value = table.value_mut(state, action);
        *value += self.learning_rate * (reward + self.discount * ahead - *value);
    }

    /// The value of `state` under the way actions are chosen while learning: a random action
    /// `epsilon` of the time, and otherwise the one valued most. Tied actions have the same
    /// value, so how a tie is settled doesn't change it. `actions` isn't empty.
    fn expected<S, A>(&self, table: &QTable<S, A>, state: &S, actions: &[A]) -> f64
    where
        S: Eq + Hash,
        A: Eq + Hash,
    {
        let row = table.row(state);
        let (mut total, mut highest) = (0.0, f64::NEG_INFINITY);
        for action in actions {
            let value = value_in(row, action);
            total += value;
            highest = highest.max(value);
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "a state has far fewer than 2^52 actions"
        )]
        let mean = total / actions.len() as f64;
        self.epsilon * mean + (1.0 - self.epsilon) * highest
    }

    /// The action to take in `state` while learning: a random one `epsilon` of the time, and
    /// otherwise the one valued most, with ties settled at random. `actions` isn't empty.
    fn choose<S, A>(&self, table: &QTable<S, A>, state: &S, actions: &[A], random: &mut Random) -> A
    where
        S: Eq + Hash,
        A: Clone + Eq + Hash,
    {
        if random.unit() < self.epsilon {
            return actions[random.below(actions.len())].clone();
        }
        let row = table.row(state);
        let (mut best, mut highest, mut tied) = (0, f64::NEG_INFINITY, 0);
        for (index, action) in actions.iter().enumerate() {
            let value = value_in(row, action);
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
        actions[best].clone()
    }
}

/// The actions the environment lists for `state`, where the episode isn't over.
fn actions_in<E: Environment>(environment: &E, state: &E::State) -> Result<Vec<E::Action>> {
    let actions = environment.actions(state);
    if actions.is_empty() {
        Err(ReinforcementError::NoActions)
    } else {
        Ok(actions)
    }
}
