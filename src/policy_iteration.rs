use std::hash::Hash;

use crate::planning::{Settings, Tables};
use crate::{Model, Plan, QTable, Result};

/// Policy iteration: works out the best way to act from a [`Model`] of the environment, by
/// improving a policy until no change makes it better.
///
/// It works out what every state is worth under one policy, by sweeps through the states
/// until no value changes by more than the tolerance. Then it changes the policy to take, in
/// each state, the action worth most by those values, and starts again. It stops when no
/// action is worth more than the policy's own by more than the tolerance. What it returns is
/// the table of what each action is worth by the last values, which as a
/// [`Policy`](crate::Policy) takes the best.
///
/// The first policy ends every episode it can, so that with a discount of 1 its values are
/// finite: in each state it takes the first action that can lead closer to an ending.
///
/// ```
/// use reinforcement::environments::{Direction, WindyGridworld};
/// use reinforcement::{Plan, Policy, PolicyIteration};
///
/// let table = PolicyIteration::new().plan(&WindyGridworld::new())?;
///
/// // The wind makes the shortest way 15 steps, each costing 1.
/// let start = WindyGridworld::START;
/// let best = table.act(&start, &Direction::ALL).unwrap();
/// assert_eq!(table.value(&start, best), -15.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyIteration {
    settings: Settings,
}

impl PolicyIteration {
    /// A `discount` of 1, a `tolerance` of 1e-9 and at most 10,000 sweeps.
    pub fn new() -> Self {
        Self {
            settings: Settings::new(),
        }
    }

    /// How much a reward one step later is worth next to one now, from 0 to 1. At 1, only the
    /// total counts, not how soon it comes.
    #[must_use]
    pub fn with_discount(mut self, discount: f64) -> Self {
        self.settings.discount = discount;
        self
    }

    /// How close is close enough: a policy's values are settled after a sweep that changes
    /// none by more than this, and an action replaces the policy's own only if it is worth
    /// more by more than this. Above 0.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.settings.tolerance = tolerance;
        self
    }

    /// The most sweeps through the states to make before giving up, counting the sweeps of
    /// every policy's values together: at least 1.
    #[must_use]
    pub fn with_max_sweeps(mut self, max_sweeps: usize) -> Self {
        self.settings.max_sweeps = max_sweeps;
        self
    }
}

impl Default for PolicyIteration {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> Plan<M> for PolicyIteration
where
    M: Model,
    M::State: Clone + Eq + Hash,
    M::Action: Clone + Eq + Hash,
{
    type Planned = QTable<M::State, M::Action>;

    fn plan(&self, model: &M) -> Result<Self::Planned> {
        let Settings {
            discount,
            tolerance,
            max_sweeps,
        } = self.settings;
        self.settings.check()?;
        let tables = Tables::read(model)?;
        let mut policy = tables.ending_policy();
        let mut values = vec![0.0; tables.len()];
        let mut sweeps = 0;
        loop {
            // What every state is worth under the policy, starting from the last policy's
            // values.
            loop {
                if sweeps == max_sweeps {
                    return Err(self.settings.not_converged());
                }
                sweeps += 1;
                let mut change: f64 = 0.0;
                for place in 0..tables.len() {
                    if tables.n_actions(place) == 0 {
                        continue;
                    }
                    let value = tables.value(&values, place, policy[place], discount);
                    change = change.max((value - values[place]).abs());
                    values[place] = value;
                }
                if change <= tolerance {
                    break;
                }
            }
            // A better action wherever there is one.
            let mut stable = true;
            for (place, action) in policy.iter_mut().enumerate() {
                if tables.n_actions(place) == 0 {
                    continue;
                }
                let own = tables.value(&values, place, *action, discount);
                let (best, value) = tables.best(&values, place, discount);
                if value > own + tolerance {
                    *action = best;
                    stable = false;
                }
            }
            if stable {
                return Ok(tables.table(&values, discount));
            }
        }
    }
}
