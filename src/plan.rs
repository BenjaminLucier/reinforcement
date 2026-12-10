use crate::{Model, Result};

/// Works out how to act from a model of the environment, without acting in it: implemented by
/// a planner's settings.
///
/// `M` is the model. A planner implements `Plan` only for the models it can use.
/// [`ValueIteration`](crate::ValueIteration) and [`PolicyIteration`](crate::PolicyIteration)
/// keep a value for every state, so one whose states can't be looked up doesn't compile.
///
/// ```
/// use reinforcement::environments::CliffWalking;
/// use reinforcement::{Plan, PolicyIteration, ValueIteration};
///
/// fn plan_with<P: Plan<CliffWalking>>(planner: P) -> reinforcement::Result<P::Planned> {
///     planner.plan(&CliffWalking::new())
/// }
///
/// let by_values = plan_with(ValueIteration::new())?;
/// let by_policies = plan_with(PolicyIteration::new())?;
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` can't plan with `{M}`",
    note = "check the model's `State` and `Action`: `ValueIteration` and `PolicyIteration` need \
            both to be `Clone + Eq + Hash`"
)]
pub trait Plan<M: Model> {
    /// What planning returns: the policy that acts.
    type Planned;

    /// Works out the policy from `model`, after checking the settings.
    ///
    /// # Errors
    ///
    /// `InvalidParameter` for a bad setting, `InvalidModel` for a model that contradicts
    /// itself, `NonFiniteReward` for a reward that is NaN or infinite, and `NotConverged` if
    /// the values haven't settled within the cap on sweeps.
    fn plan(&self, model: &M) -> Result<Self::Planned>;
}
