use crate::{Environment, Result};

/// Learns by acting in an environment: implemented by an algorithm's settings.
///
/// `E` is the environment. An algorithm implements `Learn` only for the environments it can
/// use. [`Sarsa`](crate::Sarsa) keeps a table of states, so one whose states can't be looked up
/// doesn't compile:
///
/// ```compile_fail,E0277
/// use reinforcement::{Environment, Learn, Sarsa, Step};
///
/// struct Thermostat;
///
/// impl Environment for Thermostat {
///     // A temperature: there is no end of them, and an `f64` can't be a key.
///     type State = f64;
///     type Action = bool;
///
///     fn reset(&mut self) -> f64 {
///         20.0
///     }
///
///     fn actions(&self, _state: &f64) -> Vec<bool> {
///         vec![false, true]
///     }
///
///     fn step(&mut self, _action: &bool) -> Step<f64> {
///         Step { state: 20.0, reward: 0.0, done: true }
///     }
/// }
///
/// Sarsa::new().learn(&mut Thermostat)?;
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't learn in `{E}`",
    note = "check the environment's `State` and `Action`: a tabular method such as `Sarsa` needs \
            both to be `Clone + Eq + Hash`"
)]
pub trait Learn<E: Environment> {
    /// What learning returns: the policy that acts.
    type Learned;

    /// Learns by running episodes in `environment`, after checking the settings.
    ///
    /// # Errors
    ///
    /// `InvalidParameter` for a bad setting, `NoActions` if the environment lists no action in
    /// a state where the episode isn't over, and `NonFiniteReward` for a reward that is NaN or
    /// infinite.
    fn learn(&self, environment: &mut E) -> Result<Self::Learned>;
}
