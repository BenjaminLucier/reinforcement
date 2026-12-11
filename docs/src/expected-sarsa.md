# Expected Sarsa

Expected Sarsa learns what Sarsa learns, the values of the way it acts with its random moves, but
without the luck of which next action came up. Where Sarsa's target uses the value of the one
action it took next, Expected Sarsa's uses the average over every action it could have taken,
each weighted by how likely it was to take it. Reach for it in place of Sarsa: it is steadier,
takes a higher learning rate, and costs only a pass over the next state's actions.

```rust,ignore
{{#rustdoc_include ../../examples/expected_sarsa.rs:rates}}
```

```text
learning rate 0.1: Expected Sarsa 15, Sarsa 17 steps
learning rate 0.5: Expected Sarsa 15, Sarsa 17 steps
learning rate 1: Expected Sarsa 15, Sarsa 100 steps
```

On the cliff, Expected Sarsa learns the same safe way at every learning rate. Sarsa's way changes
with the rate, and at a rate of 1 it goes round in a loop until the limit of 100 steps stops it.

## The update

The target replaces the next action's value with its expected value under the policy $\pi$ the
learner acts by:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t)
  + \alpha \left[ R_{t+1} + \gamma \sum_{a} \pi(a \mid S_{t+1}) \, Q(S_{t+1}, a)
  - Q(S_t, A_t) \right]
$$

For the epsilon-greedy policy the sum has a short form. Write $\mathcal{A}$ for the actions in
$S_{t+1}$ and $m = \lvert \mathcal{A} \rvert$ for how many there are. Each action is taken at
random with chance $\varepsilon / m$, and the greedy action gets the remaining $1 - \varepsilon$
on top:

$$
\sum_{a} \pi(a \mid S_{t+1}) \, Q(S_{t+1}, a)
= \frac{\varepsilon}{m} \sum_{a \in \mathcal{A}} Q(S_{t+1}, a)
  + (1 - \varepsilon) \max_{a} Q(S_{t+1}, a)
$$

The first term is $\varepsilon$ times the mean value of the actions; the second is the rest
times the highest. Where several actions tie for the highest, they share the $1 - \varepsilon$,
but they all have the highest value, so the sum is the same however the tie would be settled.

## Why it is steadier

Sarsa's target is a sample of this sum: on average the same, but with the luck of the next action
in it. Expected Sarsa computes the average outright, so that luck is gone. The only noise left is
the environment's own, in the reward and the next state. On the cliff, where nothing is left to
chance, a learning rate of 1 gives values with no noise at all, where Sarsa's at the same rate
swing far enough for its way to go round in a loop.

## Between Sarsa and Q-learning

With $\varepsilon = 0$ the sum is the highest value alone, which is Q-learning's target. It then
learns what Q-learning learns, bit for bit:

```rust,ignore
{{#rustdoc_include ../../examples/expected_sarsa.rs:greedy}}
```

With $\varepsilon > 0$ it is on-policy, as Sarsa is, and keeps away from the edge.

## When it fails

Its values are those of acting with random moves, so its learned way is cautious, as Sarsa's is:
on the cliff, 15 steps rather than 13. If only the final, greedy policy matters, use Q-learning.
Each update reads every action of the next state, which costs more than Sarsa where states have
many actions.

## Options

The settings of [Learning by acting](learning.md#settings), with the same defaults. See
[`ExpectedSarsa`](https://docs.rs/reinforcement/latest/reinforcement/struct.ExpectedSarsa.html).
