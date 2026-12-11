# Eligibility traces

`SarsaLambda` and `QLambda` learn as Sarsa and Q-learning do, and pass each step's update back to
the actions taken before it in the episode. Every action taken gets an **eligibility trace**, a
number that is 1 when the action is taken and fades with each step after. Each update moves every
traced value, by its trace. A reward so reaches the whole way that led to it within one episode,
fading with each step back, rather than one step back per episode. Reach for them where a goal is
many steps from where its actions were taken.

Through the wind in 30 episodes, with traces, Sarsa finds the goal; without them it doesn't yet:

```rust,ignore
{{#rustdoc_include ../../examples/eligibility_traces.rs:windy}}
```

```text
SarsaLambda: mean return -19.000 ± 0.000 over 1 episode, from -19.000 to -19.000, 19.0 steps on average
Sarsa:       mean return -1000.000 ± 0.000 over 1 episode, from -1000.000 to -1000.000, 1000.0 steps on average, 1 truncated
```

## Sarsa(λ)

After each step, Sarsa($\lambda$) works out Sarsa's error, the target less the value of the action
last taken:

$$
\delta_t = R_{t+1} + \gamma \, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)
$$

It sets the trace of the action last taken to 1, $z(S_t, A_t) \leftarrow 1$. Then it moves every
traced value by the learning rate times the error times its trace,

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \, \delta_t \, z(s, a) \quad \text{for every traced } (s, a),
$$

and fades every trace by the discount times $\lambda$,
$z(s, a) \leftarrow \gamma \lambda \, z(s, a)$.
An action taken $k$ steps ago so gets $(\gamma\lambda)^k$ of this step's update. When the episode
ends, the last update's error is from the reward alone, and the traces are dropped.

With $\lambda = 0$, every trace fades to 0 after its own step, so only the action last taken is
updated, by $\alpha \, \delta_t \cdot 1$: Sarsa's update. Multiplying by 1 is exact, so it gives
the same table as `Sarsa`, bit for bit. Nearer 1, a reward reaches further back. With $\lambda = 1$
and $\gamma = 1$, every action taken learns from everything that followed it, as
[Monte Carlo](monte-carlo.md) does.

### What the traces compute

The **λ-return** mixes the n-step returns of [n-step Sarsa](n-step-sarsa.md), each weighted by
$\lambda$ to the power of one less than its number of steps:

$$
G_t^\lambda = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_{t:t+n}
$$

The weights $(1 - \lambda)\lambda^{n-1}$ add up to 1. Moving each value towards $G_t^\lambda$
would need the whole episode first. The traces do nearly the same work as the episode goes: each
step's error is passed back to the earlier actions in the share they would have had of it in
their λ-returns. This is the backward view of Sutton and Barto's chapter 12, in its tabular form.

## Q(λ)

`QLambda` is Watkins's Q($\lambda$): Q-learning's error, with the best value in the next state,

$$
\delta_t = R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t),
$$

passed back by the traces in the same way. Then it chooses the next action. If that action is one
of the best in its state, the traces fade by $\gamma\lambda$. If it is an exploring action, every
trace is cut to 0. Q-learning learns the values of acting at the best, and what follows a random
action says nothing about those, so it isn't passed back past one.

The cut means the more it explores, the shorter its traces last. With $\lambda = 0$ it is
`QLearning`, bit for bit:

```rust,ignore
{{#rustdoc_include ../../examples/eligibility_traces.rs:lambda_zero}}
```

## Replacing and accumulating traces

By default, taking an action sets its trace to 1: a **replacing** trace. With
`with_accumulating_traces(true)`, taking it adds 1 instead: an **accumulating** trace. They differ
only when an episode takes the same action in the same state again before its trace has faded.
An accumulating trace can then grow past 1, and move a value further than the error, which on a
long loop makes learning come apart. The wind sends an early episode round in loops:

```rust,ignore
{{#rustdoc_include ../../examples/eligibility_traces.rs:accumulating}}
```

```text
replacing: 8 of 10, accumulating: 0 of 10
```

Taking an action doesn't touch the traces of the other actions in the same state.

## Cost

Each step updates every traced value, so a step costs more the longer the traces last. A trace
that fades below $10^{-6}$ is dropped: what it would still add is at most a millionth of one
update. That keeps each step's cost to the actions taken in roughly the last
$\ln 10^{-6} / \ln(\gamma\lambda)$ steps: 131 at $\gamma\lambda = 0.9$, 1,375 at 0.99. With
$\gamma = \lambda = 1$ nothing fades, and each step updates every action taken before it in the
episode.

## When they fail

- **Accumulating traces on loops**, above. Keep the default replacing traces unless you know the
  episodes don't revisit states.
- **Q($\lambda$) with a lot of exploring**: every random move ends the traces, so it learns little
  more than Q-learning. Lower epsilon, or use `SarsaLambda`, which never cuts.
- **Q($\lambda$) near a costly edge.** On the cliff it can learn the top row where Q-learning
  learns the edge. Early on, a fall's -100 is passed back by the traces to the moves before it,
  and the cells near the edge, seldom met once it keeps away, are seldom put right:

  ```rust,ignore
  {{#rustdoc_include ../../examples/eligibility_traces.rs:cliff}}
  ```

  This prints `Q(lambda) 17 steps, Q-learning 13 steps`.
- **$\lambda$ near 1** makes each value follow the luck of each episode, as many steps do in
  n-step Sarsa. The default of 0.9 suits both the wind and the random walk.

## Options

| Setting | Default | Does |
|---|---|---|
| `with_lambda` | 0.9 | how slowly a trace fades, on top of the discount: from 0 to 1 |
| `with_accumulating_traces` | `false` | whether taking an action adds 1 to its trace rather than setting it to 1 |

The other settings are those of [Learning by acting](learning.md#settings). The discount fades the
traces too. By visits, each traced value moves at 1 over its own count of visits. See
[`SarsaLambda`](https://docs.rs/reinforcement/latest/reinforcement/struct.SarsaLambda.html) and
[`QLambda`](https://docs.rs/reinforcement/latest/reinforcement/struct.QLambda.html).
