use crate::Environment;

/// An environment whose rules can be read without stepping it: every state, and where each
/// action can lead from each one and how likely that is.
///
/// A planner such as [`ValueIteration`](crate::ValueIteration) works out the best way to act
/// from the model alone, without running an episode. The model must agree with
/// [`step`](Environment::step): whatever a step can answer is among the transitions, as likely
/// as they say.
///
/// A state is terminal, worth nothing more, when [`actions`](Environment::actions) lists none
/// for it.
///
/// ```
/// use reinforcement::{End, Environment, Model, Plan, Policy, Step, Transition, ValueIteration};
///
/// /// A coin to toss or keep. Heads is worth 1 and tails nothing, and a toss ends the game.
/// struct Coin;
///
/// impl Environment for Coin {
///     type State = bool;
///     type Action = &'static str;
///
///     fn reset(&mut self) -> bool {
///         false
///     }
///
///     /// Before the game ends, toss or keep. After it, nothing.
///     fn actions(&self, over: &bool) -> Vec<&'static str> {
///         if *over { Vec::new() } else { vec!["keep", "toss"] }
///     }
///
///     fn step(&mut self, _action: &&'static str) -> Step<bool> {
///         unimplemented!("only planned, never played")
///     }
/// }
///
/// impl Model for Coin {
///     fn states(&self) -> Vec<bool> {
///         vec![false, true]
///     }
///
///     fn transitions(&self, _state: &bool, action: &&'static str) -> Vec<Transition<bool>> {
///         match *action {
///             // Keeping the coin ends the game with nothing.
///             "keep" => vec![Transition { probability: 1.0, state: true, reward: 0.0 }],
///             _ => vec![
///                 Transition { probability: 0.5, state: true, reward: 1.0 },
///                 Transition { probability: 0.5, state: true, reward: 0.0 },
///             ],
///         }
///     }
/// }
///
/// let table = ValueIteration::new().plan(&Coin)?;
/// assert_eq!(table.value(&false, &"toss"), 0.5);
/// assert_eq!(table.act(&false, &["keep", "toss"]), Some(&"toss"));
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
pub trait Model: Environment {
    /// Every state the environment can be in, terminal ones included, each once.
    ///
    /// Planning goes through them in this order, so a fixed order gives the same result every
    /// time.
    fn states(&self) -> Vec<Self::State>;

    /// Where taking `action` in `state` can lead: each next state with its probability and
    /// reward. The probabilities add up to 1. A next state may be listed more than once, and
    /// its probabilities then add up.
    ///
    /// Planners only ask about actions that [`actions`](Environment::actions) lists for
    /// `state`.
    fn transitions(
        &self,
        state: &Self::State,
        action: &Self::Action,
    ) -> Vec<Transition<Self::State>>;
}

/// One way an action can turn out in a [`Model`]: how likely it is, where it leads, and what it
/// is worth.
///
/// ```
/// use reinforcement::Transition;
///
/// // Half the time, a step to state 3 worth 1.
/// let transition = Transition { probability: 0.5, state: 3, reward: 1.0 };
/// assert_eq!(transition.state, 3);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transition<S> {
    /// How likely the action is to turn out this way, from 0 to 1.
    pub probability: f64,
    /// The state it leads to.
    pub state: S,
    /// What it is worth.
    pub reward: f64,
}
