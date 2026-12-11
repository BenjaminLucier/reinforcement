# Sarsa and Q-learning

Sarsa and Q-learning are the two basic one-step learners. After every step each moves the value
of the action it took towards the reward plus a value of the next state. They differ only in
which value of the next state: Sarsa takes the action it really goes on to take, random or not,
and Q-learning the best action there. That one difference decides whether a learner learns the
values of the way it acts or of the best way, and the cliff shows it.

```rust,ignore
{{#rustdoc_include ../../examples/sarsa_q_learning.rs:learn}}
```

```text
Sarsa:      15 steps, up to row Some(1)
Q-learning: 13 steps, up to row Some(2)
```

`way` plays the table from the start, with no random moves, and returns the cells it passes
through:

```rust,ignore
{{#rustdoc_include ../../examples/sarsa_q_learning.rs:way}}
```

Q-learning walks along the row next to the cliff, the shortest way. Sarsa keeps a row further
away, two steps longer.

## Sarsa

Sarsa is named for what each update uses: $S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}$. In $S_{t+1}$ it
first chooses its next action $A_{t+1}$, epsilon-greedy, and then moves the value of the last
one towards the reward plus the value of that choice:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t)
  + \alpha \left[ R_{t+1} + \gamma \, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]
$$

When the next action is a random one, the target includes its value, good or bad. On average
the target is $R_{t+1} + \gamma \sum_{a} \pi(a \mid S_{t+1}) \, Q(S_{t+1}, a)$, with $\pi$ the
epsilon-greedy policy it acts by. So Sarsa learns $q_\pi$: the values of acting as it does,
random moves included.

## Q-learning

Q-learning (Watkins, 1989) uses the highest value in the next state, whatever it goes on to do:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t)
  + \alpha \left[ R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t) \right]
$$

The target is a sample of the right-hand side of the Bellman equation for $q_{\ast}$. So Q-learning
learns the values of acting at the best from the next step on, however much it explores. It
chooses its next action after the update, as in Sutton and Barto; Sarsa chooses before, since it
needs the action for the target. That matters only when a step leads back to the state it left.

## On-policy and off-policy

The policy a learner acts by while learning is its **behaviour policy**; the policy whose values
it learns is its **target policy**.

- Sarsa is **on-policy**: the two are the same. It learns the values of the epsilon-greedy policy
  it follows, slips and all.
- Q-learning is **off-policy**: it acts epsilon-greedy, but learns the values of the greedy
  policy, which never slips.

On the cliff, the row next to the edge is one random move from a fall. With $\varepsilon = 0.1$
and four directions, a step there goes down, over the edge, one time in forty, at a cost of 100.
Sarsa's values count those falls, so the cells next to the edge are worth less to it, and its
greedy way keeps a row back where a slip costs a step, not a hundred. Q-learning's values are
those of a walker who never slips. For that walker the edge is safe, and the shortest way is
best.

The values say the same. From the start, Q-learning values going up at exactly the cost of the
13-step way; Sarsa values it lower, at the cost of its own way with its slips:

```rust,ignore
{{#rustdoc_include ../../examples/sarsa_q_learning.rs:values}}
```

```text
Sarsa -17.3, Q-learning -13.0
```

Which is right depends on what is wanted. Q-learning's way is the best once learning is over and
the policy plays without random moves. But while learning, it walks the edge and its random moves
throw it off. Recording both shows it, with the mean return of the last 1,000 episodes of
learning:

```rust,ignore
{{#rustdoc_include ../../examples/sarsa_q_learning.rs:online}}
```

```text
while learning: Sarsa -21.1, Q-learning -50.4
```

Where mistakes made while learning cost something real, as in a robot learning on the job, Sarsa's
caution is what is wanted. Where only the final policy matters, Q-learning's answer is better.
With $\varepsilon$ falling to 0 on a [schedule](learning.md#schedules), Sarsa's values approach
the best ones too, since its behaviour policy becomes the greedy one.

## When they fail

- **Sarsa at a high learning rate.** Sarsa's target hangs on one random next action, so its
  values swing from step to step. On the cliff with $\alpha = 0.5$, its way differs from seed to
  seed and can loop; at $\alpha = 1$ it loops. [Expected Sarsa](expected-sarsa.md) averages the
  luck out.
- **Q-learning with noisy rewards.** The highest of several noisy values is more often one that
  came out too high, so Q-learning overvalues: see [Double Q-learning](double-q-learning.md).
- **Both, with rewards far away.** A one-step update passes a reward back one step per visit. A
  goal at the end of a long walk takes many episodes to reach the start:
  [n-step Sarsa](n-step-sarsa.md) and [eligibility traces](eligibility-traces.md) pass it back
  faster.

## Options

Both have exactly the settings of [Learning by acting](learning.md#settings), with the same
defaults: a learning rate of 0.1, a discount of 1, an epsilon of 0.1, an initial value of 0,
10,000 episodes and a seed of 0. See the API docs for
[`Sarsa`](https://docs.rs/reinforcement/latest/reinforcement/struct.Sarsa.html) and
[`QLearning`](https://docs.rs/reinforcement/latest/reinforcement/struct.QLearning.html).
