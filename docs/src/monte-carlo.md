# Monte Carlo

Monte Carlo control plays a whole episode, then moves the value of each action it took towards
the return that really followed it. It uses no values of other states, only what happened, and it
learns nothing until an episode is over. Reach for it where episodes are short and end for sure,
and where what follows an action is mostly luck, such as a hand of cards.

Blackjack is Sutton and Barto's own example for it (Example 5.1):

```rust,ignore
{{#rustdoc_include ../../examples/monte_carlo.rs:blackjack}}
```

```text
learned:     mean return -0.055 ± 0.003 over 100000 episodes, from -1.000 to 1.000, 1.5 steps on average
stick on 17: mean return -0.073 ± 0.003 over 100000 episodes, from -1.000 to 1.000, 1.6 steps on average
```

The dealer keeps an edge, as in a casino, but the learned play loses less than sticking on 17 as
the dealer does. `StickOn` is the rule of [Evaluating](evaluating.md).

## The update

Once an episode of $T$ steps is over, the return after each step is worked back from the end,
$G_{T} = 0$ and

$$
G_t = R_{t+1} + \gamma \, G_{t+1},
$$

and each action taken moves towards the return that followed it:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ G_t - Q(S_t, A_t) \right]
$$

By default the learning rate is `Schedule::InverseVisits`, $\alpha = 1/k$ on the $k$-th update,
so each value is the plain average of the returns that followed it ([Learning by
acting](learning.md#the-learning-rate-as-an-average) shows why). It acts epsilon-greedy, as Sarsa
does, so it is on-policy: it learns the values of acting with its random moves.

**First visit or every visit.** An episode can take the same action in the same state more than
once. By default only the first time counts: **first-visit** Monte Carlo. With
`with_every_visit(true)`, every time counts, each with the return after it. Both come to the true
values given enough episodes.

Compared with Sarsa, its target is the real return rather than an estimate built on other values,
so it isn't misled by values that are still wrong. But the return carries the luck of every step
to the end of the episode, so it is noisier, and it needs whole episodes.

## Time limits

Every episode must end, or learning never returns, so wrap an environment that could go on for
ever in a `TimeLimit`. An episode cut short is learned from as far as it went, which is short of
what would have come. Unlike the other learners, Monte Carlo can't finish a cut-off return from the
table, so a time limit changes what it learns. In the endless environment of
[Time limits and recording](time-limits.md#time-limits), cut off after five steps:

```rust,ignore
{{#rustdoc_include ../../examples/monte_carlo.rs:truncated}}
```

```text
Monte Carlo 1.9375, Sarsa 2.000000
```

The first visit's return is the five rewards seen, $1 + \tfrac12 + \tfrac14 + \tfrac18 + \tfrac1{16}
= 1.9375$. The true value, with no cut-off, is 2, which Sarsa learns by adding the value of where
it stopped.

## When it fails

- **Long episodes that wander.** Early episodes, when the policy is poor, are long and their
  returns poor, and an average keeps them for as long as it learns, so it improves slowly. A
  constant learning rate, such as 0.1, forgets the early episodes.
- **Every visit on loops.** The later times round a loop are followed by short returns, more so in
  an episode cut short, so going round looks cheap. Keep the default first visit where episodes
  can come back to where they were.
- **A caller that owns the loop.** It can't be driven a step at a time, since it learns only at
  the end of an episode: it has no `agent`.

## Options

| Setting | Default | Does |
|---|---|---|
| `with_learning_rate` | `Schedule::InverseVisits` | how far each return moves a value |
| `with_every_visit` | `false` | learn from every time an action is taken in a state, not only the first |

The others are those of [Learning by acting](learning.md#settings), with the same defaults. See
[`MonteCarlo`](https://docs.rs/reinforcement/latest/reinforcement/struct.MonteCarlo.html).
