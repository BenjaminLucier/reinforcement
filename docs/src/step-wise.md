# Step-wise learning

`learn` runs its own loop: it resets the environment, steps it, and learns, episode after episode.
Sometimes something else owns the loop: a game engine's frame, a simulator that calls out, or a
web service where the next state comes in a later request. Then drive a learner a step at a time.
`agent` on a learner's settings returns an `Agent`, which is told each state and reward as they
come and asked for each action, with no `Environment` at all.

```rust,ignore
{{#rustdoc_include ../../examples/step_wise.rs:doors}}
```

This prints `after 50 visits it goes Some("left")`. Each visit to the hall is an episode of one
step: `start` gives the state and the actions there and returns the door to take, and `terminate`
gives the reward that door got.

All the learners but `MonteCarlo` have `agent`: `Sarsa`, `QLearning`, `ExpectedSarsa`,
`NStepSarsa`, `SarsaLambda`, `QLambda`, `DoubleQLearning` and `DynaQ`. Monte Carlo learns only at
the end of an episode, from the whole of it, so it has no step to learn from.

## An episode

An episode is a `start`, any number of `step`s, and then `terminate` or `truncate`:

```mermaid
sequenceDiagram
    participant Caller
    participant Agent
    Caller->>Agent: start(state, actions)
    Agent-->>Caller: action
    loop while the episode goes on
        Caller->>Agent: step(reward, state, actions)
        Agent-->>Caller: action
    end
    Caller->>Agent: terminate(reward), or truncate(reward, state, actions)
```

| Call | Tells the agent | Returns |
|---|---|---|
| `start(state, actions)` | the first state, and the actions there | the action to take |
| `step(reward, state, actions)` | the last action's reward, where it led, and the actions there | the next action |
| `terminate(reward)` | the last reward, on an ending of the episode's own | nothing |
| `truncate(reward, &state, actions)` | the last reward, and the state it was cut short in | nothing |

The two endings are two methods, because they need different things: a cut-off needs the state it
stopped in, since the step is worth its reward plus that state's value; an ending has no state to
give. [Time limits and recording](time-limits.md#why-a-cut-off-isnt-an-ending) explains why they
are learned from differently.

What the agent has learned is a `QTable`, read at any time with `table` or taken with
`into_table`. It is a `Policy`, so it acts on the best it knows without learning or exploring.
`episodes` is how many episodes have ended, which the schedules of epsilon and the learning rate
count, and `is_in_episode` says whether to call `start` or `step` next.

## The loop `learn` runs

`learn` is this loop run against an environment, and an agent driven by it gives the same table,
bit for bit:

```rust,ignore
{{#rustdoc_include ../../examples/step_wise.rs:loop}}
```

That makes it the place to start when adapting a loop of your own: replace the environment's
calls with yours.

## What each learner does at each call

The one-step learners update the value of an action as soon as they are told what it led to. The
others keep some state between calls:

- **`NStepSarsa`** keeps the steps whose $n$ rewards aren't all known. Each `step` updates the
  action $n$ steps back, once there have been $n$, and `terminate` or `truncate` updates those
  still waiting, oldest first. Until the $n$-th step of an episode, `table` shows nothing of it.
- **`DynaQ`** updates, remembers the step, and makes its planning updates before the call
  returns, the end of an episode included.
- **`SarsaLambda` and `QLambda`** update every action traced in the episode at each call, and drop
  the traces when it ends.
- **`DoubleQLearning`** tosses its coin at each call that learns and updates one of its two
  tables; `table` shows their mean.

`into_table` drops an episode under way without learning from its last action, along with any
steps still waiting, traces or memory.

## Refused calls

A call out of turn, or with a reward that isn't finite, is refused with an error, and changes
nothing: not the table, the episode under way, the episode count or the random numbers. The agent
goes on as if the call hadn't been made.

```rust,ignore
{{#rustdoc_include ../../examples/step_wise.rs:refused}}
```

| Error | When |
|---|---|
| `NoEpisode` | `step`, `terminate` or `truncate` with no episode started |
| `EpisodeUnderway` | `start` while an episode is under way: end it first |
| `NoActions` | an empty list of actions to `start`, `step` or `truncate` |
| `NonFiniteReward` | a reward that is NaN or infinite |
| `InvalidParameter` | a bad setting, from `agent` itself |

Starting while an episode is under way is refused rather than taken to abandon it: an abandoned
episode would leave its last action unlearned and the episode count where it was, which a caller
rarely means. The settings are checked by `agent`, as `learn` checks them; the number of episodes
is checked but not used, since the agent learns from as many as it is given.

States and actions need the same bounds as for `learn`, `Clone + Eq + Hash`. `start` and `step`
take the state by value, since the agent keeps it until the next call.
