# Errors

Every fallible call in this crate returns `Result<T>`, short for
`std::result::Result<T, ReinforcementError>`. Anything an environment, a model or a caller can
hand back is checked, and refused with an error rather than a panic or a silent NaN in the table.
`ReinforcementError` is `#[non_exhaustive]`, so a `match` on it needs a `_` arm.

| Error | Means | From |
|---|---|---|
| `InvalidParameter { name, reason }` | a setting or argument out of range | `learn`, `agent`, `plan`, `evaluate`, `Evaluator::evaluate`, `QTable::from_entries`, `FrozenLake::from_rows`, `Bandit::update` |
| `NoActions` | no action to take in a state where the episode isn't over | `learn`, `evaluate`, `Agent` |
| `NonFiniteReward { value }` | a reward that is NaN or infinite | `learn`, `evaluate`, `plan`, `Agent`, `Bandit::update` |
| `NoEpisode` | an `Agent` told of a step with no episode started | `Agent` |
| `EpisodeUnderway` | an `Agent` asked to start while an episode is under way | `Agent::start` |
| `InvalidModel { reason }` | a model that contradicts itself | `plan` |
| `NotConverged { sweeps }` | planning reached its cap on sweeps before the values settled | `plan` |

`name` is the setting as it is spelled in its method, such as `epsilon` for `with_epsilon`, and
`reason` says what is required. Both are `&'static str`, and the error prints them:

```text
invalid epsilon: must be from 0 to 1
```

## When settings are checked

A learner's or planner's settings are checked when learning or planning starts, not when they are
set, so building one never fails. `agent` checks them as `learn` does, and returns the error
before any step. Settings that apply to one learner only, such as `NStepSarsa`'s steps or the
lambda of the traces, are checked after the shared ones.

A refused call changes nothing. An `Agent` goes on exactly as if the call hadn't been made: the
same table, episode, count and random numbers. A learner that fails part way through `learn`
returns the error and no table.

## Panics

A few calls panic instead, where the argument can only be a mistake in the calling code and there
is no result to carry an error:

| Call | Panics when |
|---|---|
| `TimeLimit::new` | the limit is 0 |
| `Recorder::window_means` | the window is 0 |
| `RandomWalk::with_states` | there are 0 states |
| `TicTacToe`'s `step` | the game is over, or the cell isn't free |
| a bandit's constructor and `with_` methods | there are no arms, or a setting is out of range |
| `BernoulliArms::new` | there are no chances, or one isn't from 0 to 1 |
| `Bandit::pulls`, `Bandit::mean`, `BernoulliArms::pull` | the arm isn't one of them |

A bandit's settings panic because `select` can't fail: checking them at every select would make
each caller handle an error that can only be a bug. The learners never call `step` with an action
that wasn't listed, so `TicTacToe`'s panic is for code that drives it by hand.
