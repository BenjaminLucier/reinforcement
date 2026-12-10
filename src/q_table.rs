use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::Hash;

use crate::{Policy, ReinforcementError, Result};

#[cfg(feature = "serde")]
mod format;

/// What a tabular method such as [`Sarsa`](crate::Sarsa) learns: a value for every state and
/// action it met, which is how much reward it expects from taking the action there and carrying
/// on.
///
/// As a [`Policy`] it takes the action with the highest value.
///
/// A table outlives the process in two ways. [`entries`](QTable::entries) and
/// [`initial_value`](QTable::initial_value) read everything out of it, to store in any format,
/// and [`from_entries`](QTable::from_entries) builds it back. With the `serde` feature it is
/// also `Serialize` and `Deserialize` when its states and actions are:
///
/// ```
/// use reinforcement::environments::CliffWalking;
/// use reinforcement::{Learn, QLearning, QTable};
///
/// let table = QLearning::new().with_episodes(100).learn(&mut CliffWalking::new())?;
/// # #[cfg(feature = "serde")]
/// # {
/// // With `features = ["serde"]`, and serde_json's `float_roundtrip` for the exact values.
/// let json = serde_json::to_string(&table).unwrap();
/// let loaded: QTable<_, _> = serde_json::from_str(&json).unwrap();
/// assert_eq!(loaded, table);
/// # }
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[derive(Debug, Clone)]
pub struct QTable<S, A> {
    values: HashMap<S, HashMap<A, f64>>,
    /// Every state and action with a value, in the order each was first given one, so that
    /// nothing read out of the table depends on how a `HashMap` orders its keys.
    order: Vec<(S, A)>,
    initial: f64,
}

impl<S: Eq + Hash, A: Eq + Hash> QTable<S, A> {
    /// An empty table, where everything is worth `initial` until it is tried.
    pub(crate) fn new(initial: f64) -> Self {
        Self {
            values: HashMap::new(),
            order: Vec::new(),
            initial,
        }
    }

    /// A table with `entries`, each a state, an action and its value, where everything else is
    /// worth `initial_value`: what [`entries`](QTable::entries) and
    /// [`initial_value`](QTable::initial_value) read out of a table builds it again, the same
    /// in every value and as a policy. The entries keep the order they come in.
    ///
    /// ```
    /// use reinforcement::environments::{CliffWalking, Direction};
    /// use reinforcement::{Environment, Learn, Policy, QLearning, QTable};
    ///
    /// let mut cliff = CliffWalking::new();
    /// let table = QLearning::new().with_episodes(100).learn(&mut cliff)?;
    ///
    /// // Kept in any format, as plain values.
    /// let initial = table.initial_value();
    /// let kept: Vec<_> = table.entries().map(|(cell, way, value)| (*cell, *way, value)).collect();
    ///
    /// let loaded = QTable::from_entries(initial, kept)?;
    /// assert_eq!(loaded, table);
    /// let start = cliff.reset();
    /// assert_eq!(loaded.act(&start, &Direction::ALL), table.act(&start, &Direction::ALL));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InvalidParameter`](ReinforcementError::InvalidParameter) if `initial_value` or a value is
    /// NaN or infinite, or if a state and action come twice, which a table never gives.
    pub fn from_entries(
        initial_value: f64,
        entries: impl IntoIterator<Item = (S, A, f64)>,
    ) -> Result<Self>
    where
        S: Clone,
        A: Clone,
    {
        let invalid = |name, reason| Err(ReinforcementError::InvalidParameter { name, reason });
        if !initial_value.is_finite() {
            return invalid("initial_value", "must be a finite number");
        }
        let mut table = Self::new(initial_value);
        for (state, action, value) in entries {
            if !value.is_finite() {
                return invalid("entries", "every value must be a finite number");
            }
            let row = table.values.entry(state.clone()).or_default();
            match row.entry(action.clone()) {
                Entry::Occupied(_) => {
                    return invalid("entries", "each state and action may come only once");
                }
                Entry::Vacant(entry) => {
                    entry.insert(value);
                    table.order.push((state, action));
                }
            }
        }
        Ok(table)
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

    /// What everything was worth before it was tried, and still is where it never was: the
    /// learner's `with_initial_value`, or 0 from a planner.
    pub fn initial_value(&self) -> f64 {
        self.initial
    }

    /// Every state and action the table has a value for, with the value.
    ///
    /// They come in the order each was first given a value: as learning met them, or as
    /// [`from_entries`](QTable::from_entries) was given them. The same settings and seed give
    /// the same order on every machine, and a table built from these entries gives them back in
    /// the same order.
    ///
    /// ```
    /// use reinforcement::environments::CliffWalking;
    /// use reinforcement::{Learn, QLearning};
    ///
    /// let table = QLearning::new().with_episodes(100).learn(&mut CliffWalking::new())?;
    /// for (cell, direction, value) in table.entries().take(3) {
    ///     println!("{cell:?} {direction:?} {value}");
    /// }
    /// assert!(table.entries().all(|(state, action, value)| table.value(state, action) == value));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    pub fn entries(&self) -> impl ExactSizeIterator<Item = (&S, &A, f64)> {
        self.order
            .iter()
            .map(|(state, action)| (state, action, self.values[state][action]))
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
        let row = self.values.entry(state.clone()).or_default();
        match row.entry(action.clone()) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                self.order.push((state.clone(), action.clone()));
                entry.insert(self.initial)
            }
        }
    }
}

/// Two tables are equal when they start from the same initial value and hold the same values
/// for the same states and actions, in whatever order those were met. A value equal to the
/// initial one still counts as held: a table that holds it differs from one that doesn't.
impl<S: Eq + Hash, A: Eq + Hash> PartialEq for QTable<S, A> {
    fn eq(&self, other: &Self) -> bool {
        self.initial == other.initial && self.values == other.values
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
