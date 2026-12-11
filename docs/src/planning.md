# Planning with a model

When the rules of an environment can be written down, the best way to act can be worked out from
them without acting at all. A **model** says, for every state and action, where the action can
lead, how likely that is and what it is worth. `ValueIteration` and `PolicyIteration` read a model
and return the same `QTable` a learner would, with the exact values. Reach for planning where the
rules are known and the states few enough to list, and to check what a learner learned against the
right answer.

```rust,ignore
{{#rustdoc_include ../../examples/planning.rs:cliff}}
```

This prints `from the start: Up, worth -13`: the shortest way, worked out in a few sweeps through
the states, with no episode played.

## Models

A `Model` is an `Environment` with two more methods:

| Method | Returns |
|---|---|
| `states(&self) -> Vec<State>` | every state, terminal ones included, each once |
| `transitions(&self, state, action) -> Vec<Transition<State>>` | where `action` in `state` can lead |

A `Transition` is one way an action can turn out: its `probability`, the `state` it leads to and
its `reward`. The probabilities of an action add up to 1. A state is terminal when `actions` lists
none for it. Here is a model of a coin to toss or keep:

```rust,ignore
{{#rustdoc_include ../../examples/planning.rs:model}}
```

```rust,ignore
{{#rustdoc_include ../../examples/planning.rs:coin}}
```

A toss is worth $\tfrac12 \cdot 1 + \tfrac12 \cdot 0 = 0.5$, more than keeping, so the plan
tosses. Its `step` is never called: planning reads only the rules. A model must agree with `step`
where it is played, as the built-in ones do.

`CliffWalking`, `WindyGridworld`, `RandomWalk`, `FrozenLake` and `Taxi` are models, and so is a
`Recorder` of one. `TicTacToe`, `Blackjack` and `TimeLimit` aren't.

## Value iteration

Write $p(s', r \mid s, a)$ for the chance that $a$ in $s$ leads to $s'$ with reward $r$. The
values of acting at the best, $v_{\ast}(s)$, satisfy the **Bellman optimality equation**: a state is
worth what its best action is worth, its expected reward plus the discounted value of where it
leads.

$$
v_{\ast}(s) = \max_{a} \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma \, v_{\ast}(s') \right]
$$

Value iteration turns the equation into an update. It starts with every state worth 0 and sweeps
through the states in the order `states` lists them, setting each to the right-hand side by the
values so far:

$$
V(s) \leftarrow \max_{a} \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma \, V(s') \right]
$$

A sweep uses the values already updated in the same sweep. It stops after a sweep that changes no
value by more than the tolerance. Terminal states stay at 0. What it returns is the value of every
action by the final values,

$$
Q(s, a) = \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma \, V(s') \right],
$$

which as a `Policy` takes the best.

## Policy iteration

Policy iteration improves a policy until no change makes it better. It alternates two steps:

1. **Evaluate** the policy $\pi$: sweep through the states, setting each to the value of the
   action $\pi(s)$ takes, $V(s) \leftarrow \sum_{s', r} p(s', r \mid s, \pi(s)) [r + \gamma V(s')]$,
   until no value changes by more than the tolerance.
2. **Improve** it: in each state, take the action worth most by those values, if it is worth more
   than the policy's own by more than the tolerance.

It stops when no state changes its action. The first policy takes, in each state, the first action
that can lead closer to an ending, so that with a discount of 1 its values are finite: a policy
that never ended, such as walking into a wall for ever, would have no value to settle on where
every step costs something.

Both planners give the same answer. On the slippery frozen lake, both work out that the start is
worth $14/17$, about 0.8235:

```rust,ignore
{{#rustdoc_include ../../examples/planning.rs:lake}}
```

```text
the start is worth 0.8235 and 0.8235
mean return 0.740 ± 0.004 over 10000 episodes, from 0.000 to 1.000, 45.0 steps on average, 1063 truncated
```

That value is the chance of getting across with no limit on the steps, every slip allowed for. The
safest way is slow, so under Gymnasium's limit of 100 steps some crossings are cut short, and it
gets across 74% of the time.

## When it fails

- **No way to end.** With a discount of 1, a state from which no way ever ends, where steps cost
  something, has no finite value. Its value keeps falling with every sweep, and planning stops with
  `NotConverged` after the cap on sweeps. Lower the discount, and it has one.
- **A model that contradicts itself.** A state listed twice, a transition to a state that isn't
  listed, a probability outside 0 to 1, or an action whose probabilities don't add up to 1 (within
  $10^{-9}$, for rounding) is refused with `InvalidModel`. A reward that isn't finite is
  `NonFiniteReward`.
- **Too many states.** Every sweep visits every state and every action, so the cost grows with
  both. Planning reads the whole model into memory first.
- **Rules you don't know.** Then learn instead. [Dyna-Q](dyna-q.md) plans too, from a model it
  learns by acting.

## Options

Both planners have the same settings:

| Setting | Default | Does |
|---|---|---|
| `with_discount` | 1 | $\gamma$: what a reward one step later is worth, next to one now, from 0 to 1 |
| `with_tolerance` | $10^{-9}$ | how close is close enough: a sweep that changes no value by more than this ends it |
| `with_max_sweeps` | 10,000 | the most sweeps before giving up with `NotConverged`; for policy iteration, over all its evaluations |

They implement `Plan`, as the learners implement `Learn`: `plan(&model)` returns the table. See
[`ValueIteration`](https://docs.rs/reinforcement/latest/reinforcement/struct.ValueIteration.html) and
[`PolicyIteration`](https://docs.rs/reinforcement/latest/reinforcement/struct.PolicyIteration.html).
