# Learners

A learner is a method for learning values by acting. This crate has nine, all tabular: each keeps
a value for every state and action it meets, and returns them as a `QTable`. They share the
settings and the epsilon-greedy way of acting of [Learning by acting](learning.md), and differ in
what each step's update moves a value towards, and when.

Each is two types: its settings, such as `Sarsa`, which implement `Learn`, and what learning
returns, a `QTable`, which implements `Policy`. So a function can take any of them:

```rust,ignore
{{#rustdoc_include ../../examples/learners.rs:generic}}
```

```rust,ignore
{{#rustdoc_include ../../examples/learners.rs:compare}}
```

```text
          Sarsa: 17 steps
      QLearning: 13 steps
  ExpectedSarsa: 15 steps
     NStepSarsa: 17 steps
    SarsaLambda: 17 steps
        QLambda: 15 steps
DoubleQLearning: 17 steps
          DynaQ: 13 steps
     MonteCarlo: 17 steps
```

With the defaults on the cliff, Q-learning and Dyna-Q learn the shortest way, along the edge.
The others keep away from it. Why is the subject of the first page, [Sarsa and
Q-learning](sarsa-q-learning.md).

## The learners

| Learner | Learns from | Learns the values of | Page |
|---|---|---|---|
| `Sarsa` | the reward and the value of the next action taken | its own way of acting | [Sarsa and Q-learning](sarsa-q-learning.md) |
| `QLearning` | the reward and the best value in the next state | acting at the best | [Sarsa and Q-learning](sarsa-q-learning.md) |
| `ExpectedSarsa` | the reward and the mean value of the next state | its own way of acting | [Expected Sarsa](expected-sarsa.md) |
| `NStepSarsa` | the next $n$ rewards and the value $n$ steps on | its own way of acting | [n-step Sarsa](n-step-sarsa.md) |
| `SarsaLambda` | as `Sarsa`, passed back along the episode | its own way of acting | [Eligibility traces](eligibility-traces.md) |
| `QLambda` | as `QLearning`, passed back along the episode | acting at the best | [Eligibility traces](eligibility-traces.md) |
| `DoubleQLearning` | as `QLearning`, with two tables | acting at the best | [Double Q-learning](double-q-learning.md) |
| `MonteCarlo` | the whole return, once the episode is over | its own way of acting | [Monte Carlo](monte-carlo.md) |
| `DynaQ` | as `QLearning`, and steps it remembers | acting at the best | [Dyna-Q](dyna-q.md) |

All but `MonteCarlo` can also be driven a step at a time by a caller who owns the loop, as in a
game engine or a web service: see [Step-wise learning](step-wise.md).

## Choosing one

- **Start with `QLearning`** where only the learned policy matters, or `ExpectedSarsa` where the
  agent's random moves while learning cost something real. Both are one-step methods with few
  settings.
- **Rewards a long way from the actions that earned them**, as in a long walk to a goal, reach
  back faster with `NStepSarsa` or eligibility traces (`SarsaLambda`, `QLambda`).
- **Steps that are expensive**, a slow simulator say, are put to more use by `DynaQ`, if an
  action in a state always leads to the same place.
- **Noisy rewards** that make some action look better than it is call for `DoubleQLearning`.
- **Short episodes decided by chance**, such as a hand of cards, suit `MonteCarlo`.
- **Rules you can write down** need no learning at all: [plan](planning.md) instead.
