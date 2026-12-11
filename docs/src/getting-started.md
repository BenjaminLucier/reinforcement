# Getting started

Add the crate, with the `serde` feature if you will save what is learned:

```sh
cargo add reinforcement
cargo add reinforcement --features serde
```

It needs Rust 1.88 or newer.

## A first program

`CliffWalking` is a grid of 4 rows by 12 columns. The agent starts in the bottom left corner and
the goal is in the bottom right. The cells between them are a cliff: stepping onto one costs 100
and sends the agent back to the start. Every other step costs 1, so the best way is the shortest
one that keeps off the cliff. This program learns it with Q-learning:

```rust,ignore
{{#rustdoc_include ../../examples/getting_started.rs:all}}
```

It prints:

```text
mean return -13.000 ± 0.000 over 1 episode, from -13.000 to -13.000, 13.0 steps on average
from Cell { row: 3, column: 0 } it goes Some(Up)
```

`QLearning::new()` holds the settings, here a learning rate of 0.5 and 500 episodes. `learn`
plays those episodes in the environment, mostly taking the action it values most and sometimes a
random one, and after every step it moves the value of what it did towards what it saw. It
returns a `QTable`: a value for every state and action it met.

The table is a `Policy`: in each state it takes the action with the highest value. `evaluate`
plays it, with no random moves, and reports the **return** of each episode, its rewards added
up. A return of -13 is 13 steps, each costing 1: up from the start, along the row above the
cliff, and down to the goal. From the start, the policy goes up.

## Where next

- How an environment works, and how to write your own: [Environments](environments.md).
- What a value is and how it is learned: [Learning by acting](learning.md).
- Why Q-learning walks along the edge where Sarsa keeps away from it:
  [Sarsa and Q-learning](sarsa-q-learning.md).
- Driving a learner from a game loop or a web service: [Step-wise learning](step-wise.md).
