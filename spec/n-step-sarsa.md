---
code: [src/n_step_sarsa.rs, src/agent.rs, src/tabular.rs]
tests: [tests/n_step_sarsa.rs, tests/n_step_agent.rs]
---
# n-step SARSA

Learning from the next n rewards: on-policy n-step SARSA, from Sutton and Barto, section 7.2.

## How it works
`NStepSarsa` acts as `Sarsa` does: it mostly takes the action it values most, and sometimes a
random one. It keeps the last n steps it took, each with its state, action and reward. Once it has
n of them and has chosen its next action, it moves the value of the oldest towards the n rewards,
each discounted once more than the one before, plus the value of that next action discounted n
times. Then it drops the oldest and goes on.

When the episode ends, the steps still waiting are learned from, oldest first, with fewer rewards
than n.

`agent` returns an `Agent` the caller drives a step at a time, with no environment: see
[Step-wise learning](step-wise.md). `learn` is that agent driven through the environment, so the
two give the same table for the same settings, seed and steps.

## Rules
- The settings, their checks and their defaults are those of `Sarsa`, plus the number of steps:
  4 unless set, and at least 1. Like the others it is checked when learning starts, and 0 is
  refused as an invalid `steps`.
- With 1 step it gives the same table as `Sarsa`, bit for bit, for the same settings and seed. It
  chooses each action at the same moment, before any update, so it draws the same random numbers
  in the same order. A return is worked out from the last reward back, so with one step it is the
  same sum: the reward plus the discount times the value ahead.
- A terminated episode: each step still waiting learns from the rewards left after it and nothing
  more. An episode shorter than n learns that way from every step.
- A truncated episode: the state it stopped in isn't an ending, so an action is chosen there, as
  `Sarsa` does, but not taken. Each step still waiting learns from the rewards up to the cut plus
  the value of that action, discounted once for each step from it to the cut. Oldest first, each
  reads that value as it stands at its own update, after the updates before it.
- By visits, the learning rate counts the updates of the action in the state, one per step learned
  from.
- Within an episode the values are moved from the first step forward, as each falls out of the
  window.
- It keeps at most n steps at a time, so memory doesn't grow with the length of an episode.
- Driven by hand, `step` updates the value of the step n back once there have been n,
  `terminate` and `truncate` update the steps still waiting as an ending and a cut-off do above,
  and `into_table` drops them unlearned.
- The same settings and seed give the same table on every machine, if the environment repeats
  itself too.
- A state where the episode isn't over and no action is listed is refused, as is a reward that is
  NaN or infinite.

## Not obvious
With as many steps as any episode has, it learns from the whole return after each step, which is
every-visit Monte Carlo. With a learning rate by visits the values agree with `MonteCarlo`'s every
visit only up to rounding: Monte Carlo averages the returns of an episode from the last step back,
and this from the first forward. On the random walk they agree within 10^-12, and the walks are
the same, since the environment draws its own steps. Where actions are chosen, a difference in the
last bit can settle a tie the other way and the two drift apart. A truncated episode is where they
differ for real: Monte Carlo learns a short return, and this the value of where it stopped.

Because a truncated episode bootstraps from where it stopped, a time limit doesn't change what is
learned, as it doesn't for `Sarsa`. With a reward of 1 a step for ever and a discount of 0.5, a
state is worth 2. Cut off after five steps, any number of steps learns 2.

On the 19-state random walk with a left end worth -1, the book's Example 7.1, after 10 episodes
with a learning rate of 0.2, the root mean square error against the true values, averaged over
100 walks, is 0.41 with 1 step, 0.31 with 2, 0.19 with 4, 0.20 with 8 and 0.31 with 16. A reward
at an end reaches n states in one episode instead of one, but with too many steps each value
follows the luck of a single walk.

On the cliff under a limit of 100, 4 steps learn the way along the top row, 17 steps, as `Sarsa`
does under the same limit. On the taxi under Gymnasium's limit of 200, after the default 10,000
episodes, 4 steps get a mean return of 7.6 and deliver every passenger, against 7.9 for `Sarsa`.
8 steps get -9.3, with some passengers not delivered, and 6.8 after 30,000 episodes. With more
steps each value carries the random actions of more steps after it, a pickup or drop-off in the
wrong place costing 10, so it is noisier, and with a fixed epsilon it learns the values of acting
with those random actions over a longer stretch.
