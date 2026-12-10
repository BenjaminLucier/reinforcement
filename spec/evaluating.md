---
code: [src/evaluate.rs]
tests: [tests/evaluate.rs, tests/time_limit.rs]
---
# Evaluating

Play a policy for a number of episodes and report how it did.

## How it works
`evaluate` runs episodes of an environment, taking the policy's action in every state. An episode's
return is its rewards added up. The report gives the mean return, how many episodes were played,
and how many of them were truncated.

## Rules
- The policy plays as it is: no random actions, and nothing is learned.
- Returns are not discounted.
- An episode is over when it is terminated or truncated. A truncated one counts towards the mean
  with the rewards it got.
- No episodes is refused.
- A state where the episode isn't over and the environment lists no action, or the policy chooses
  none, is refused.
- A reward that is NaN or infinite is refused.
- The report prints as `mean return 0.977 over 10000 episodes`.

## Not obvious
The environment carries on from where learning left it, so for `TicTacToe` the games played are
new ones, not the ones learned from.
