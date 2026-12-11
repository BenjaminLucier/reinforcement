use std::hash::Hash;

use crate::planning::{Settings, Tables};
use crate::{Model, Plan, QTable, Result};

/// Value iteration: works out what every state is worth under the best way to act, from a
/// [`Model`] of the environment.
///
/// It goes through the states again and again, each time setting what a state is worth to
/// what its best action is worth by the values so far. It stops once a sweep changes no value
/// by more than the tolerance. What it returns is the table of what each action is worth by
/// those values, which as a [`Policy`](crate::Policy) takes the best.
///
/// The Bellman optimality equation it solves:
/// [the book](https://benjaminlucier.github.io/reinforcement/planning.html#value-iteration).
///
/// ```
/// use reinforcement::environments::{CliffWalking, Direction};
/// use reinforcement::{Plan, Policy, ValueIteration};
///
/// let table = ValueIteration::new().plan(&CliffWalking::new())?;
///
/// // The shortest way runs along the cliff's edge, in 13 steps that cost 1 each.
/// let start = CliffWalking::START;
/// let best = table.act(&start, &Direction::ALL).unwrap();
/// assert_eq!(*best, Direction::Up);
/// assert_eq!(table.value(&start, best), -13.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ValueIteration {
    settings: Settings,
}

impl ValueIteration {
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

    /// How close is close enough: planning stops after a sweep that changes no value by more
    /// than this. Above 0.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.settings.tolerance = tolerance;
        self
    }

    /// The most sweeps through the states to make before giving up: at least 1.
    #[must_use]
    pub fn with_max_sweeps(mut self, max_sweeps: usize) -> Self {
        self.settings.max_sweeps = max_sweeps;
        self
    }
}

impl Default for ValueIteration {
    fn default() -> Self {
        Self::new()
    }
}

impl<M> Plan<M> for ValueIteration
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
        let mut values = vec![0.0; tables.len()];
        for _ in 0..max_sweeps {
            let mut change: f64 = 0.0;
            for place in 0..tables.len() {
                if tables.n_actions(place) == 0 {
                    continue;
                }
                let (_, best) = tables.best(&values, place, discount);
                change = change.max((best - values[place]).abs());
                values[place] = best;
            }
            if change <= tolerance {
                return Ok(tables.table(&values, discount));
            }
        }
        Err(self.settings.not_converged())
    }
}
