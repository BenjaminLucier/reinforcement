---
code: [src/evaluate.rs]
tests: [tests/evaluate.rs, tests/time_limit.rs]
---
# Evaluating

Play a policy for a number of episodes and report how it did.

## How it works
`evaluate` runs episodes of an environment, taking the policy's action in every state. An episode's
return is its rewards added up. The report gives how many episodes were played, the mean return,
how far the returns spread, the lowest and highest return, the mean number of steps in an episode,
and how many episodes were truncated.

An episode that reaches the cap on steps without ending is cut short there and counted as
truncated, so a policy that never ends an episode still finishes. The cap is 10,000 steps.
`Evaluator::with_max_steps` sets another, and `evaluate` is `Evaluator::new().evaluate`.

The spread is the sample standard deviation of the returns. The standard error is that over the
square root of the number of episodes: how far the mean might be from what the policy would get on
average over endless episodes.

## Rules
- The policy plays as it is: no random actions, and nothing is learned.
- Returns are not discounted.
- An episode is over when it is terminated or truncated, or when it reaches the cap on steps. One
  cut short either way counts towards the mean with the rewards it got, its steps count towards
  the mean length, and it counts once in `truncated`.
- The cap is 10,000 steps by default. An episode that ends of its own accord on the last step
  allowed counts as ended, not truncated, as with `TimeLimit`. A cap of 0 is refused.
- The standard deviation divides by one less than the number of episodes. With one episode it and
  the standard error are 0.
- No episodes is refused.
- A state where the episode isn't over and the environment lists no action, or the policy chooses
  none, is refused.
- A reward that is NaN or infinite is refused.
- The report prints on one line, as `mean return 0.977 ± 0.002 over 10000 episodes, from -1.000
  to 1.000, 3.4 steps on average`: the mean with its standard error, the range and the mean
  length. One episode is `over 1 episode`. Where episodes were truncated it ends with how many, as
  `, 12 truncated`.

## Not obvious
The cap counts as a truncation rather than an error so that the report still comes back, with
the loops visible in `truncated`, as they are when a `TimeLimit` cuts them. The learners have no
such cap: they trust every episode to end, and a `TimeLimit` is the way to make sure. 10,000 is
far more steps than an episode of the environments here takes, and a looping policy at that cap
costs a moment per episode.

The environment carries on from where learning left it, so for `TicTacToe` the games played are
new ones, not the ones learned from.

The spread is worked out as the returns come, by Welford's method, not from a sum of squares. Three
returns of a billion and 1, 2 and 3 have a standard deviation of exactly 1 that way. Their squares
are too large for a sum of them to keep the 1, 2 and 3. It uses only arithmetic and a square root,
which are the same on every machine.

The mean is every reward added up, in the order they came, over the number of episodes. Welford's
method keeps a running mean of its own, which can differ from that in the last bit, and is used
only for the spread.

A deterministic policy on an environment with no luck in it, such as `CliffWalking`, plays the same
episode every time: a spread of 0. One episode is then enough. Where there is luck, the standard
error says how many episodes are enough.

Per-episode returns aren't in the report, which stays small and `Copy`. Evaluate through a
[recorder](recorder.md) to have them.
