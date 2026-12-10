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

    /// An [`Agent`](crate::Agent) was told what an action led to, but no episode was under way:
    /// `start` comes first.
    #[error("no episode under way: start one first")]
    NoEpisode,

    /// An [`Agent`](crate::Agent) was asked to start an episode while one was under way: end it
    /// with `terminate` or `truncate` first.
    #[error("an episode is under way: end it first")]
    EpisodeUnderway,

    /// A [`Model`](crate::Model) that contradicts itself: a state listed twice, a transition
    /// to a state it doesn't list, or an action whose probabilities don't add up to 1.
    #[error("invalid model: {reason}")]
    InvalidModel {
        /// What is wrong with it.
        reason: &'static str,
    },

    /// Planning reached its cap on sweeps before the values settled. Raise the cap or the
    /// tolerance, or lower the discount: with a discount of 1, a problem where some state can
    /// never reach an ending may have no answer.
    #[error("values not settled within {sweeps} sweeps")]
    NotConverged {
        /// The cap that was reached.
        sweeps: usize,
    },
}
