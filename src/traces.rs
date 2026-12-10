use std::collections::HashMap;
use std::hash::Hash;

use crate::QTable;

/// A trace below this is dropped once it has decayed. What it would still have added to a value
/// is at most this share of one step's update, and dropping it keeps each step's cost to the
/// pairs met in roughly the last `ln(1e-6) / ln(discount * lambda)` steps: 131 at a product of
/// 0.9. A trace that decays to exactly 0, as every trace does with a lambda of 0, is dropped too.
const DROPPED_BELOW: f64 = 1e-6;

/// The settings of an eligibility trace, shared by `SarsaLambda` and `QLambda`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Trace {
    /// How fast a trace fades, on top of the discount: from 0 to 1.
    pub(crate) lambda: f64,
    /// Whether a visit adds 1 to a trace, rather than setting it to 1.
    pub(crate) accumulating: bool,
}

impl Trace {
    /// A lambda of 0.9, and replacing traces.
    pub(crate) fn new() -> Self {
        Self {
            lambda: 0.9,
            accumulating: false,
        }
    }
}

/// The eligibility traces of an episode: how much of each update each state and action taken
/// recently gets. Kept in the order first traced, so nothing depends on how a `HashMap` orders
/// its keys.
#[derive(Debug, Clone)]
pub(crate) struct Traces<S, A> {
    /// Each state and action with a trace, and the trace, in the order first traced.
    pairs: Vec<(S, A, f64)>,
    /// Where each state and action is in `pairs`.
    index: HashMap<(S, A), usize>,
}

impl<S, A> Traces<S, A>
where
    S: Clone + Eq + Hash,
    A: Clone + Eq + Hash,
{
    pub(crate) fn new() -> Self {
        Self {
            pairs: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// Marks `action` in `state` as just taken: its trace is set to 1, or has 1 added if
    /// `accumulating`.
    pub(crate) fn visit(&mut self, state: S, action: A, accumulating: bool) {
        let key = (state, action);
        if let Some(&at) = self.index.get(&key) {
            let trace = &mut self.pairs[at].2;
            *trace = if accumulating { *trace + 1.0 } else { 1.0 };
        } else {
            let (state, action) = key.clone();
            self.index.insert(key, self.pairs.len());
            self.pairs.push((state, action, 1.0));
        }
    }

    /// Moves the value of every traced state and action by `rate(state, action)` times `error`
    /// times its trace. Each update reads only its own value, so their order changes nothing.
    ///
    /// A trace of 1 multiplies exactly, so a single pair with a trace of 1 is moved by
    /// `rate * (seen - value)` bit for bit, as the one-step update moves it.
    pub(crate) fn update(
        &self,
        table: &mut QTable<S, A>,
        error: f64,
        rate: impl Fn(&S, &A) -> f64,
    ) {
        for (state, action, trace) in &self.pairs {
            let value = table.value_mut(state, action);
            *value += rate(state, action) * error * trace;
        }
    }

    /// Multiplies every trace by `by`, and drops those that fall below [`DROPPED_BELOW`].
    pub(crate) fn decay(&mut self, by: f64) {
        let before = self.pairs.len();
        for pair in &mut self.pairs {
            pair.2 *= by;
        }
        self.pairs.retain(|(_, _, trace)| *trace >= DROPPED_BELOW);
        if self.pairs.len() != before {
            self.index.clear();
            for (at, (state, action, _)) in self.pairs.iter().enumerate() {
                self.index.insert((state.clone(), action.clone()), at);
            }
        }
    }

    /// Drops every trace: at the end of an episode, and for Watkins's Q(lambda), after an
    /// action that isn't the best.
    pub(crate) fn clear(&mut self) {
        self.pairs.clear();
        self.index.clear();
    }
}
