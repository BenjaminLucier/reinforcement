/// What an agent acts in: it has a state, takes an action, and answers with a reward and the
/// next state.
///
/// An episode runs from [`reset`](Environment::reset) until a [`Step`] says how it came to an
/// [`End`]. Every episode must end. Wrap an environment that could go on forever in a
/// [`TimeLimit`](crate::environments::TimeLimit), which cuts its episodes short.
///
/// Chance belongs to the environment: one that rolls dice or has an opponent holds its own
/// seed. Whatever an action's result depends on must be in the state, or there is nothing for
/// an agent to learn from.
///
/// ```
/// use reinforcement::{End, Environment, Learn, Policy, Sarsa, Step};
///
/// /// A corridor of five squares. The agent starts on the left, and the exit is on the right.
/// struct Corridor {
///     position: u8,
/// }
///
/// #[derive(Clone, PartialEq, Eq, Hash, Debug)]
/// enum Move {
///     Left,
///     Right,
/// }
///
/// impl Environment for Corridor {
///     type State = u8;
///     type Action = Move;
///
///     fn reset(&mut self) -> u8 {
///         self.position = 0;
///         self.position
///     }
///
///     fn actions(&self, _state: &u8) -> Vec<Move> {
///         vec![Move::Left, Move::Right]
///     }
///
///     fn step(&mut self, action: &Move) -> Step<u8> {
///         match action {
///             Move::Left => self.position = self.position.saturating_sub(1),
///             Move::Right => self.position += 1,
///         }
///         // Every step costs a little, so the shortest way out is the best.
///         let end = (self.position == 4).then_some(End::Terminated);
///         Step { state: self.position, reward: -1.0, end }
///     }
/// }
///
/// let policy = Sarsa::new().with_episodes(500).learn(&mut Corridor { position: 0 })?;
/// assert_eq!(policy.act(&0, &[Move::Left, Move::Right]), Some(&Move::Right));
/// # Ok::<(), reinforcement::ReinforcementError>(())
/// ```
pub trait Environment {
    /// What the agent sees, and decides from.
    type State;
    /// What the agent can do.
    type Action;

    /// Starts a new episode and returns its first state.
    fn reset(&mut self) -> Self::State;

    /// The actions that can be taken in `state`. There is at least one unless the episode is
    /// over there.
    fn actions(&self, state: &Self::State) -> Vec<Self::Action>;

    /// Takes `action` in the current state.
    ///
    /// The algorithms in this crate only take actions that
    /// [`actions`](Environment::actions) lists for the current state, and never step once an
    /// episode has ended. What an environment does otherwise is its own choice.
    fn step(&mut self, action: &Self::Action) -> Step<Self::State>;
}

/// What an [`Environment`] answers an action with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step<S> {
    /// The state the action led to.
    pub state: S,
    /// How good that was. Higher is better.
    pub reward: f64,
    /// How the episode ended, if this step ended it.
    pub end: Option<End>,
}

/// How an episode came to an end.
///
/// The difference matters to what is learned from the last step. After an ending there is
/// nothing more to come, so the step is worth its reward alone. After a cut-off there would
/// have been, so the step is worth its reward plus the value of the state it stopped in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum End {
    /// The episode reached an ending of its own: a game won, an exit found. Nothing follows.
    Terminated,
    /// The episode was cut short from outside, by a time limit say. It could have gone on from
    /// the state it stopped in.
    Truncated,
}
