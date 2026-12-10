use std::collections::HashMap;
use std::hash::Hash;

use crate::Policy;

/// What a tabular method such as [`Sarsa`](crate::Sarsa) learns: a value for every state and
/// action it met, which is how much reward it expects from taking the action there and carrying
/// on.
///
/// As a [`Policy`] it takes the action with the highest value.
#[derive(Debug, Clone)]
pub struct QTable<S, A> {
    values: HashMap<S, HashMap<A, f64>>,
    initial: f64,
}

impl<S: Eq + Hash, A: Eq + Hash> QTable<S, A> {
    /// An empty table, where everything is worth `initial` until it is tried.
    pub(crate) fn new(initial: f64) -> Self {
        Self {
            values: HashMap::new(),
            initial,
        }
    }

    /// The value of taking `action` in `state`. What was never tried is worth the value the
    /// table started with: 0, unless `with_initial_value` set another.
    ///
    /// ```
    /// use reinforcement::environments::TicTacToe;
    /// use reinforcement::{Environment, Learn, Policy, Sarsa};
    ///
    /// let mut game = TicTacToe::new();
    /// let table = Sarsa::new().with_episodes(20_000).learn(&mut game)?;
    ///
    /// // A win is worth 1, and from its opening move it expects to win most games.
    /// let empty = game.reset();
    /// let free = game.actions(&empty);
    /// let opening = table.act(&empty, &free).unwrap();
    /// assert!(table.value(&empty, opening) > 0.5);
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn value(&self, state: &S, action: &A) -> f64 {
        value_in(self.row(state), action, self.initial)
    }

    /// What everything was worth before it was tried.
    pub(crate) fn initial(&self) -> f64 {
        self.initial
    }

    /// How many states have a value for at least one action.
    pub fn n_states(&self) -> usize {
        self.values.len()
    }

    /// The values of the actions tried in `state`, if any were.
    pub(crate) fn row(&self, state: &S) -> Option<&HashMap<A, f64>> {
        self.values.get(state)
    }

    /// The value of taking `action` in `state`, to change. It starts at the initial value.
    pub(crate) fn value_mut(&mut self, state: &S, action: &A) -> &mut f64
    where
        S: Clone,
        A: Clone,
    {
        self.values
            .entry(state.clone())
            .or_default()
            .entry(action.clone())
            .or_insert(self.initial)
    }
}

/// The value of `action` in one state's `row`: `initial` if it was never tried.
pub(crate) fn value_in<A: Eq + Hash>(
    row: Option<&HashMap<A, f64>>,
    action: &A,
    initial: f64,
) -> f64 {
    row.and_then(|row| row.get(action))
        .copied()
        .unwrap_or(initial)
}

impl<S: Eq + Hash, A: Eq + Hash> Policy<S, A> for QTable<S, A> {
    /// The action with the highest value. Ties go to the one listed first, which is also what a
    /// state never met gets, since everything there is worth the same.
    fn act<'a>(&self, state: &S, actions: &'a [A]) -> Option<&'a A> {
        let row = self.row(state);
        let mut best: Option<(&A, f64)> = None;
        for action in actions {
            let value = value_in(row, action, self.initial);
            if best.is_none_or(|(_, highest)| value > highest) {
                best = Some((action, value));
            }
        }
        best.map(|(action, _)| action)
    }
}
