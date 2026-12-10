---
code: [src/agent.rs, src/tabular.rs, src/sarsa.rs, src/q_learning.rs, src/expected_sarsa.rs, src/error.rs]
tests: [tests/step_wise.rs]
---
# Step-wise learning

`Sarsa`, `QLearning` and `ExpectedSarsa` driven one step at a time by their caller, with no
environment: for a game engine's frame, a simulator that calls out, or a web service where the next
state comes in a later request.

## How it works
`agent` on the settings returns an `Agent`. The caller tells it each episode as it happens. `start`
gives it the first state and the actions there, and returns the action to take. `step` gives it
the reward that action got, the state it led to and the actions there, and returns the next
action. The episode ends with `terminate`, given the last reward, when it reached an ending of its
own, or with `truncate`, given the last reward and the state and actions it was cut short in.

The agent learns from each step as `learn` does, and `learn` is this loop run against an
environment. What it has learned is a `QTable`, read with `table` at any time or taken with
`into_table`. The table is a policy, so it acts on the best it knows without learning or
exploring.

## Rules
- Settings are checked by `agent`, with the same errors as `learn`. The number of episodes is
  checked but not used: the agent learns from as many as it is given.
- An episode is `start`, any number of `step`s, then `terminate` or `truncate`.
- `step`, `terminate` or `truncate` with no episode under way is refused with `NoEpisode`.
- `start` while an episode is under way is refused with `EpisodeUnderway`. The episode goes on; end
  it to start another.
- An empty list of actions is refused with `NoActions` by `start`, `step` and `truncate`.
- A reward that is NaN or infinite is refused with `NonFiniteReward`.
- A refused call changes nothing: not the table, the episode under way, the episode count or the
  random numbers. The agent goes on exactly as if the call had not been made.
- `terminate` learns from the reward alone. `truncate` learns from the reward plus the value of the
  state it was cut short in, as a step would, and returns no action.
- The episode count, which the schedules of epsilon and the learning rate run on, goes up by one
  when an episode ends. Episodes are counted from 0, and each episode's epsilon is set when it
  starts.
- `into_table` drops an episode under way without learning from its last action.
- Driven by the loop `learn` runs, an agent gives the table `learn` gives, bit for bit.
- The same settings, seed and calls give the same actions and table on every machine.
- States and actions need the same bounds as for `learn`, and no environment.
- `NStepSarsa` and `MonteCarlo` aren't step-wise yet.

## Not obvious
Ending an episode is two methods rather than one taking an `End`, because the two endings need
different things. A cut-off needs the state it stopped in, and an ending has none to give. With
two methods neither can be given the wrong arguments.

`truncate` chooses an action in the state it was cut short in and throws it away. SARSA needs it,
since it learns from the value of the action it would take next. Q-learning and expected SARSA
don't, but `learn` has always chosen it before seeing the episode was over, and choosing it keeps
the random numbers, and so the tables, the same as before.

Starting while an episode is under way is refused rather than taken to abandon the episode. An
abandoned episode would leave its last action unlearned from and the episode count where it was,
which a caller would rarely mean.

The agent keeps the state it is given by `start` and `step` until the next call, so those take it
by value. `truncate` only reads its state.

A bandit is asked and told in the same way, but has no state and no episodes.
