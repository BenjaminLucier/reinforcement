# Environments

An environment is what an agent acts in. It has a state, lists the actions that can be taken
there, and answers each action with a reward and the next state. Every learner in this crate
learns by acting in one, so this is where to start: with one of the environments built in, or
one of your own that models your problem.

An environment is a type that implements `Environment`. Here is a corridor of five squares, with
the exit on the right and a cost of 1 for every step:

```rust,ignore
{{#rustdoc_include ../../examples/environments.rs:corridor}}
```

Learning in it is one line, and the policy learned walks straight to the exit:

```rust,ignore
{{#rustdoc_include ../../examples/environments.rs:learn}}
```

This prints a mean return of -4: four steps right, each costing 1.

## The agent and the environment

The agent and the environment take turns. In state $S_t$ the agent takes action $A_t$. The
environment answers with a reward $R_{t+1}$ and the next state $S_{t+1}$, and the agent takes its
next action there. An **episode** is one run of this, from a `reset` to a step that ends it:

$$
S_0, A_0, R_1, S_1, A_1, R_2, \ldots, S_{T-1}, A_{T-1}, R_T, S_T
$$

with $T$ the step on which it ended.

```mermaid
flowchart LR
    agent["agent (a learner, or a policy)"] -- "action A_t" --> env["Environment"]
    env -- "reward R_t+1, state S_t+1, end" --> agent
```

The trait has three methods, one for each part of the turn:

| Method | Does |
|---|---|
| `reset(&mut self) -> State` | starts a new episode and returns its first state |
| `actions(&self, state) -> Vec<Action>` | lists the actions that can be taken in `state` |
| `step(&mut self, action) -> Step<State>` | takes `action` in the current state |

A `Step` holds the `state` the action led to, its `reward` as an `f64` (higher is better), and
`end`: `None` while the episode goes on, or how it ended.

## Writing your own

A few rules make an environment something an agent can learn from:

- **The state holds what matters.** Whatever an action's result depends on must be in the state,
  or the agent has nothing to tell the cases apart by. In the corridor that is the position. A
  game against an opponent needs the whole board, not only the last move.
- **Chance belongs to the environment.** One that rolls dice or plays an opponent holds its own
  random numbers, with a seed, as the built-in ones do. The learners' seeds cover only their own
  random moves.
- **States and actions can be keys.** The learners keep a table indexed by state and action, so
  both must be `Clone + Eq + Hash`. A state of `f64` doesn't compile, with an error that says
  so. A temperature or a position on a line has no end of values to list anyway: group it into
  bands first.
- **The learners only take listed actions.** They never take an action that `actions` didn't
  list for the current state, and never step after an episode has ended. What `step` does
  otherwise is up to you; it may panic, as `TicTacToe` does for a cell that isn't free.

## How an episode ends

An episode ends in one of two ways, and `End` tells them apart:

- `End::Terminated`: the episode reached an ending of its own, such as a game won or an exit
  found. Nothing follows, and the state it ended in is worth nothing more.
- `End::Truncated`: the episode was cut short from outside, by a time limit say. It could have
  gone on from the state it stopped in.

The difference matters to what is learned from the last step, and the next chapter,
[Time limits and recording](time-limits.md), explains why. An environment of your own usually
only terminates: truncating is the job of `TimeLimit`.

A state is **terminal** when the episode is over there. `actions` should list no actions for a
terminal state, and at least one for any other: a learner that meets a state with no actions
before the episode has ended stops with `NoActions`.

Every episode must end. The learners have no cap on the steps of an episode of their own, so an
environment that never ends one makes learning hang. Wrap such an environment in a `TimeLimit`.
`evaluate` does have a cap, 10,000 steps, so a policy that loops can't make it hang either:
see [Evaluating](evaluating.md#the-cap-on-steps).

## Built-in environments

`reinforcement::environments` has seven environments to try methods on. Most come from Sutton and
Barto's book, with its rewards, so results can be compared with its figures.

| Environment | State | Actions | Rewards | Model |
|---|---|---|---|---|
| `TicTacToe` | `Board` | a free cell, 0 to 8 | win 1, loss -1, else 0 | no |
| `CliffWalking` | `Cell` | `Direction` | -1 a step, -100 off the cliff | yes |
| `WindyGridworld` | `Cell` | `Direction` | -1 a step | yes |
| `RandomWalk` | `usize` | `()` | 1 at the right end | yes |
| `FrozenLake` | `Cell` | `Direction` | 1 at the goal | yes |
| `Taxi` | `TaxiState` | `TaxiAction` | -1 a step, 20 to deliver, -10 misplaced | yes |
| `Blackjack` | `Hand` | `Play` | win 1, loss -1, draw 0 | no |

- **`TicTacToe`:** the agent plays X, against an opponent who plays at random. Each step is the
  agent's move and the opponent's reply.
- **`CliffWalking`:** the grid of [Getting started](getting-started.md). The shortest way runs
  along the cliff's edge, in 13 steps. Sutton and Barto's Example 6.6.
- **`WindyGridworld`:** a grid of 7 by 10 where a wind blows the agent up in the middle columns.
  The shortest way overshoots the goal and comes back to it, in 15 steps. Example 6.5.
- **`RandomWalk`:** a row of states that the walk steps left or right at random. There is one
  action, so nothing to decide: it is a test of how well a method learns values, whose answers
  `RandomWalk::value` gives exactly. Five states by default, as in Example 6.2; Example 7.1 is
  `RandomWalk::new().with_states(19).with_left_reward(-1.0)`.
- **`FrozenLake`:** a crossing between holes in the ice, where a move goes where it was aimed
  one time in three and to either side otherwise. The lakes of 4 by 4 and 8 by 8 are
  [Gymnasium](https://gymnasium.farama.org)'s; `with_slippery(false)` makes the ice firm.
- **`Taxi`:** pick a passenger up at one of four landmarks and set them down at another, in 500
  states. Gymnasium's `Taxi-v3`, after Dietterich (2000).
- **`Blackjack`:** a hand against a dealer who sticks on 17, from an endless deck. Example 5.1.

The environments with luck in them (`TicTacToe`, `RandomWalk`, `FrozenLake`, `Taxi` and
`Blackjack`) take a seed with `with_seed`, 0 by default. The same seed gives the same games,
episode after episode from the first.

A frozen lake can have a layout of your own, a string per row:

```rust,ignore
{{#rustdoc_include ../../examples/environments.rs:lake}}
```

`from_rows` refuses rows of different lengths, letters other than the four, more or fewer than
one start, and a lake with no goal.

The last column says which are a `Model` as well: an environment whose rules can be read
without stepping it, which [Planning with a model](planning.md) uses. `TicTacToe` isn't, since
it has thousands of boards to list, and neither is `Blackjack`, whose outcome on sticking hangs on
the dealer's whole draw.

Gymnasium cuts its frozen lake off after 100 steps (200 for the large one) and its taxi after
200. Wrap them in a `TimeLimit` for the same.
