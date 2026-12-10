use std::collections::HashMap;
use std::hash::Hash;

use crate::{Model, QTable, ReinforcementError, Result};

/// How far an action's probabilities may add up to something other than 1, to allow for
/// rounding: three thirds, say.
const SLACK: f64 = 1e-9;

/// The settings the planners share.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Settings {
    pub(crate) discount: f64,
    pub(crate) tolerance: f64,
    pub(crate) max_sweeps: usize,
}

impl Settings {
    /// A `discount` of 1, a `tolerance` of 1e-9 and at most 10,000 sweeps.
    pub(crate) fn new() -> Self {
        Self {
            discount: 1.0,
            tolerance: 1e-9,
            max_sweeps: 10_000,
        }
    }

    pub(crate) fn check(&self) -> Result<()> {
        let invalid = |name, reason| Err(ReinforcementError::InvalidParameter { name, reason });
        if !(0.0..=1.0).contains(&self.discount) {
            return invalid("discount", "must be from 0 to 1");
        }
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) {
            return invalid("tolerance", "must be above 0 and finite");
        }
        if self.max_sweeps == 0 {
            return invalid("max_sweeps", "must be at least 1");
        }
        Ok(())
    }

    /// The error for running out of sweeps.
    pub(crate) fn not_converged(&self) -> ReinforcementError {
        ReinforcementError::NotConverged {
            sweeps: self.max_sweeps,
        }
    }
}

/// One way an action can turn out, with the next state as its place in the list of states.
#[derive(Debug, Clone, Copy)]
struct Outcome {
    probability: f64,
    next: usize,
    reward: f64,
}

/// A model read once and checked: its states in order, and for each the actions it lists with
/// where they lead.
#[derive(Debug)]
pub(crate) struct Tables<S, A> {
    states: Vec<S>,
    actions: Vec<Vec<(A, Vec<Outcome>)>>,
}

impl<S: Clone + Eq + Hash, A: Clone + Eq + Hash> Tables<S, A> {
    /// Reads `model`, refusing one that contradicts itself or has a reward that isn't finite.
    pub(crate) fn read<M>(model: &M) -> Result<Self>
    where
        M: Model<State = S, Action = A>,
    {
        let invalid = |reason| Err(ReinforcementError::InvalidModel { reason });
        let states = model.states();
        let mut places = HashMap::with_capacity(states.len());
        for (place, state) in states.iter().enumerate() {
            if places.insert(state, place).is_some() {
                return invalid("a state is listed more than once");
            }
        }
        let mut actions = Vec::with_capacity(states.len());
        for state in &states {
            let mut row = Vec::new();
            for action in model.actions(state) {
                let mut outcomes = Vec::new();
                let mut total = 0.0;
                for transition in model.transitions(state, &action) {
                    if !(0.0..=1.0).contains(&transition.probability) {
                        return invalid("a probability must be from 0 to 1");
                    }
                    if !transition.reward.is_finite() {
                        return Err(ReinforcementError::NonFiniteReward {
                            value: transition.reward,
                        });
                    }
                    let Some(&next) = places.get(&transition.state) else {
                        return invalid("a transition leads to a state that isn't listed");
                    };
                    total += transition.probability;
                    outcomes.push(Outcome {
                        probability: transition.probability,
                        next,
                        reward: transition.reward,
                    });
                }
                if (total - 1.0).abs() > SLACK {
                    return invalid("the probabilities of an action must add up to 1");
                }
                row.push((action, outcomes));
            }
            actions.push(row);
        }
        Ok(Self { states, actions })
    }

    /// How many states there are.
    pub(crate) fn len(&self) -> usize {
        self.states.len()
    }

    /// How many actions the state in `place` has. None means it is terminal.
    pub(crate) fn n_actions(&self, place: usize) -> usize {
        self.actions[place].len()
    }

    /// The value of taking the `action`th action in the state in `place`: its expected reward
    /// plus the discounted value of where it leads, by `values`.
    pub(crate) fn value(&self, values: &[f64], place: usize, action: usize, discount: f64) -> f64 {
        self.actions[place][action]
            .1
            .iter()
            .map(|outcome| outcome.probability * (outcome.reward + discount * values[outcome.next]))
            .sum()
    }

    /// The best action in the state in `place` by `values`, with its value. Ties go to the one
    /// listed first. The state has at least one action.
    pub(crate) fn best(&self, values: &[f64], place: usize, discount: f64) -> (usize, f64) {
        let mut best = (0, f64::NEG_INFINITY);
        for action in 0..self.n_actions(place) {
            let value = self.value(values, place, action, discount);
            if value > best.1 {
                best = (action, value);
            }
        }
        best
    }

    /// A policy, as the action to take in each state, that ends every episode it can: each
    /// state takes the first action that may lead to a state already sure to end, working out
    /// from the terminal ones. A state that can't end takes its first action.
    pub(crate) fn ending_policy(&self) -> Vec<usize> {
        let mut ends: Vec<bool> = self.actions.iter().map(Vec::is_empty).collect();
        let mut policy = vec![0; self.len()];
        loop {
            let found: Vec<(usize, usize)> = (0..self.len())
                .filter(|&place| !ends[place])
                .filter_map(|place| {
                    let leads_on = |(_, outcomes): &(A, Vec<Outcome>)| {
                        outcomes
                            .iter()
                            .any(|outcome| outcome.probability > 0.0 && ends[outcome.next])
                    };
                    let action = self.actions[place].iter().position(leads_on)?;
                    Some((place, action))
                })
                .collect();
            if found.is_empty() {
                return policy;
            }
            for (place, action) in found {
                policy[place] = action;
                ends[place] = true;
            }
        }
    }

    /// The table of what every action is worth by `values`.
    pub(crate) fn table(&self, values: &[f64], discount: f64) -> QTable<S, A> {
        let mut table = QTable::new(0.0);
        for (place, state) in self.states.iter().enumerate() {
            for (index, (action, _)) in self.actions[place].iter().enumerate() {
                *table.value_mut(state, action) = self.value(values, place, index, discount);
            }
        }
        table
    }
}
