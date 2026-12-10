/// Picks the action to take in a state.
///
/// What an algorithm learns is a policy. Write one of your own for a baseline to beat, or for a
/// rule you already trust:
///
/// ```
/// use reinforcement::environments::TicTacToe;
/// use reinforcement::{Policy, evaluate};
///
/// /// Takes the first free cell.
/// struct FirstFree;
///
/// impl<S> Policy<S, usize> for FirstFree {
///     fn act<'a>(&self, _state: &S, actions: &'a [usize]) -> Option<&'a usize> {
///         actions.first()
///     }
/// }
///
/// let report = evaluate(&FirstFree, &mut TicTacToe::new(), 100)?;
/// assert!(report.mean_return < 1.0);
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
pub trait Policy<S, A> {
    /// The action to take in `state`, out of `actions`: the ones the environment lists for it.
    ///
    /// `None` only when `actions` is empty.
    fn act<'a>(&self, state: &S, actions: &'a [A]) -> Option<&'a A>;
}
