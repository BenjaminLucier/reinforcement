# Design

This crate is a handful of traits and the types that implement them. This page explains how they
fit together and why, for anyone writing an environment, a policy or a learner of their own, or
contributing.

```mermaid
flowchart LR
    env["Environment"] -- "Learn::learn" --> table["QTable"]
    model["Model"] -- "Plan::plan" --> table
    settings["learner settings"] -- "agent()" --> agent["Agent"]
    agent -- "table()" --> table
    table -- "is a" --> policy["Policy"]
    policy -- "evaluate" --> report["Evaluation"]
```

## The traits

| Trait | Implemented by | Main method |
|---|---|---|
| `Environment` | what an agent acts in | `reset`, `actions`, `step` |
| `Model: Environment` | an environment whose rules can be read | `states`, `transitions` |
| `Learn<E>` | a learner's settings | `learn(&self, &mut E) -> Result<Self::Learned>` |
| `Plan<M>` | a planner's settings | `plan(&self, &M) -> Result<Self::Planned>` |
| `Policy<S, A>` | what learning and planning return, or a rule of your own | `act(&self, &S, &[A]) -> Option<&A>` |
| `Bandit` | a way of choosing an arm | `select`, `update` |

**An algorithm is two types.** Its settings, such as `Sarsa`, implement `Learn`; what learning
returns, a `QTable`, implements `Policy`. Settings have no `act`, so acting on a policy that hasn't
been learned doesn't compile, and learning with one set of settings in two environments gives two
independent tables. Settings are plain values: `Clone`, `PartialEq`, built with `with_` methods,
and checked when learning starts.

**`Learn` and `Plan` are generic over what they use.** A learner implements `Learn<E>` only for
environments whose states and actions are `Clone + Eq + Hash`, so an environment with a state of
`f64` fails to compile, with a message that names the bound. A planner implements `Plan<M>` only
for models. Both return an associated type, so a function can take any learner, as in
[Learners](learners.md).

**`Policy` takes the actions.** `act` is given the actions the environment lists for the state,
and picks one of them, so a policy can't choose an action that isn't allowed, and the same table
works however the environment lists them.

**Wrappers are environments.** `TimeLimit` and `Recorder` implement `Environment` by passing
through to the one they wrap, so learners and `evaluate` take them unchanged. `Recorder<E>` is also
a `Model` when `E` is, since recording changes no rule; `TimeLimit` isn't, since its count of steps
isn't in the state.

**Bandits are asked and told.** A bandit is neither a `Learn` nor a `Policy`: those run a loop
against an environment, while a bandit's pulls happen elsewhere, often in a web request. So it has
`select` and `update`, and the caller runs the loop.

## One agent, many rules

The step-wise learners share one type, `Agent`. Inside, each is a rule for what to learn from a
step: a one-step target (Sarsa's next action, Q-learning's best action, Expected Sarsa's mean), n
steps, Dyna-Q's replay, the two kinds of traces, or double Q-learning's two tables. `learn` on each
of them is the step-wise loop run against the environment, as
[Step-wise learning](step-wise.md#the-loop-learn-runs) shows, so there is one implementation of
each method, not two, and the two ways of learning give the same table bit for bit.

That is why a learner with its extra setting at a neutral value is another learner exactly:
`NStepSarsa` with 1 step is `Sarsa`, `SarsaLambda` with a lambda of 0 is `Sarsa`, `DynaQ` with 0
planning steps is `QLearning`, and `ExpectedSarsa` with an epsilon of 0 is `QLearning`. The tests
check each of these to the bit.

`MonteCarlo` shares the settings but has its own loop, since it learns only from whole episodes.

## The table

A `QTable<S, A>` is a map from state to a map from action to value, and an initial value for
everything not in it. Learning adds a state and action the first time it updates one, so the table
holds only what was met, and `n_states` is how many states that is.

Beside the map it keeps the list of states and actions in the order each was first given a value.
`entries` reads in that order, and Dyna-Q's memory and the eligibility traces keep the same kind of
list, so nothing the crate does depends on the order a `HashMap` happens to iterate in.

## The same result everywhere

The same settings and seed give the same table on every machine, to the bit:

- The random numbers are the crate's own SplitMix64, seeded by `with_seed`, rather than a
  dependency whose stream could change between versions. Environments with luck hold their own.
- Every sum is taken in a fixed order, and the exponential schedule multiplies rather than calling
  `powi`, whose last digit may vary.
- The bandits need a logarithm and powers, for UCB1's bound and Thompson sampling's draws. Rust's
  `ln` and `powf` don't promise the same last digit everywhere, and one digit can flip which arm is
  higher, so they use `libm`, which computes them in plain Rust.

Ties are settled in two ways, each for a reason. While learning, tied actions are each as likely to
be taken, so a learner doesn't favour the first action listed before it knows anything. A
`QTable` acting as a `Policy` gives a tie to the action listed first, so that playing it is
deterministic.

## What is left out, and why

| Left out | Because |
|---|---|
| Neural networks and deep reinforcement learning | Out of scope: this crate is the tabular methods, done exactly. |
| Function approximation | The same: every state gets its own row. |
| A step-wise `MonteCarlo` | It learns only from whole episodes. |
| Learning on from a saved table | A loaded table is a policy to act on; learners keep more than the table. |
| Dyna-Q+, prioritized sweeping, Peng's Q($\lambda$), double Sarsa | Variations the book covers that aren't here yet. |
| `rand` | Its stream can change between versions, and the results must not. |

The [spec](https://github.com/BenjaminLucier/reinforcement/tree/main/spec) folder records each rule
the crate follows, with the reasons for the ones that aren't obvious, and lists the tests that
check them.
