/// Shorthand for a `Result` whose error is [`ReinforcementError`].
pub type Result<T, E = ReinforcementError> = std::result::Result<T, E>;

/// Every fallible operation in this crate returns this error.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReinforcementError {
    /// A setting or argument outside its valid range.
    #[error("invalid {name}: {reason}")]
    InvalidParameter {
        /// The setting, as in `epsilon` for `with_epsilon`, or the argument.
        name: &'static str,
        /// What is required of it.
        reason: &'static str,
    },

    /// The episode isn't over, but there is no action to take: the environment listed none, or
    /// the policy chose none.
    #[error("no action to take in a state where the episode isn't over")]
    NoActions,

    /// A reward that is NaN or infinite.
    #[error("non-finite reward {value}")]
    NonFiniteReward {
        /// The reward.
        value: f64,
    },
}
