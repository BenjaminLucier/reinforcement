---
code: [src/environment.rs, src/learn.rs, src/policy.rs, src/q_table.rs, src/sarsa.rs, src/random.rs, src/error.rs]
tests: [tests/sarsa.rs]
---
# Learning

An algorithm learns by acting in an environment, and returns a policy that picks actions.

## How it works
An environment has a state, lists the actions that can be taken in it, and answers an action with
a reward, the next state and whether the episode is over. An episode runs from a reset until then.

`Sarsa` keeps a value for every state and action it meets: the reward it expects from taking the
action there and carrying on. While learning it mostly takes the action it values most, and
sometimes a random one. After each step it moves the value of what it just did towards the reward
it got plus the value of what it will do next.

What it returns is the table of values. As a policy, the table takes the action valued most.

## Rules
- Settings are checked when learning starts, not when they are set. The learning rate is above 0
  and at most 1, the discount and epsilon are from 0 to 1, and there is at least one episode.
- The defaults are 10,000 episodes, a learning rate of 0.1, a discount of 1, an epsilon of 0.1 and
  a seed of 0.
- The same settings and seed give the same table on every machine, if the environment repeats
  itself too.
- While learning, actions with the same value are each as likely to be taken.
- The value learned from is that of the action really taken next, random or not.
- The last step of an episode is learned from its reward alone.
- A state where the episode isn't over and no action is listed is refused.
- A reward that is NaN or infinite is refused.
- What was never tried is worth 0.
- The table's policy gives ties to the action listed first, so a state never met gets the first
  action. With no actions it gives none.
- States and actions must be usable as keys, or learning doesn't compile.

## Not obvious
There is no limit on the steps in an episode. Ending an episode is the environment's job, as with
Gymnasium's time limit, so an environment that never ends one hangs learning.

Values start at 0 and there is no setting for it. Starting higher makes an agent try everything
once, which is worth adding when an environment needs it.

Epsilon stays the same throughout. SARSA learns the values of the policy it follows, random
actions included, so with a fixed epsilon it learns to keep away from moves that are only good
if no slip follows.

The random numbers are the crate's own SplitMix64, as in recommend, to keep the results the same
across machines and versions without depending on `rand`.
