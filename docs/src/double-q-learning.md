# Double Q-learning

Double Q-learning learns what Q-learning learns, the values of acting at the best, without
Q-learning's habit of overvaluing actions whose rewards are noisy. It keeps two tables. Each step
updates one of them, picked by a coin; that table picks the best next action, and the other table
says what it is worth. Reach for it where rewards vary a lot from one try to the next, and
Q-learning prefers an action that only looks good.

Sutton and Barto's Example 6.7 shows the problem. From state A, going right ends the episode with
nothing. Going left leads to B, also with nothing, and from B each of ten actions ends the episode
with a reward drawn from a normal distribution with a mean of -0.1. Left is worth -0.1 and right
0, so right is better:

```rust,ignore
{{#rustdoc_include ../../examples/double_q_learning.rs:environment}}
```

How often each learner goes left from A, in episodes 10 to 49, over 300 runs:

```rust,ignore
{{#rustdoc_include ../../examples/double_q_learning.rs:compare}}
```

```text
left from A: Q-learning 0.91, double Q-learning 0.20
```

Q-learning goes the wrong way nine times in ten. Double Q-learning does so two times in ten, near
the 5% that its random moves alone give.

## The maximization bias

Q-learning's target uses $\max_a Q(B, a)$. Each $Q(B, a)$ is an estimate of $-0.1$ built from a
few noisy rewards: some come out above it and some below. The highest of the ten is the one that
came out highest, so it is above $-0.1$ more often than not, and usually above 0. Then left looks
better than right.

In general, if each estimate $\hat Q(a)$ is right on average, $\mathbb{E}[\hat Q(a)] = q(a)$, the
highest of them is not:

$$
\mathbb{E}\left[ \max_a \hat Q(a) \right]
  \ge \max_a \mathbb{E}\left[ \hat Q(a) \right] = \max_a q(a)
$$

The highest estimate is at least the estimate of the truly best action, so its average is at least
that action's value; it is more wherever another action's estimate can come out higher. This is
the **maximization bias**. The cause is that the same estimates choose the action and value it: an
action is chosen because its estimate came out high, and then that high estimate is used.

## The update

Double Q-learning (van Hasselt, 2010) keeps two tables, $Q_1$ and $Q_2$, so the choice and the
value come from estimates whose errors are independent. After each step a fair coin picks one to
update. If it is $Q_1$, the best next action is picked by $Q_1$,

$$
A^{\ast} = \mathop{\mathrm{argmax}}\limits_{a} Q_1(S_{t+1}, a),
$$

and the value learned from is $Q_2$'s value of it:

$$
Q_1(S_t, A_t) \leftarrow Q_1(S_t, A_t)
  + \alpha \left[ R_{t+1} + \gamma \, Q_2(S_{t+1}, A^{\ast}) - Q_1(S_t, A_t) \right]
$$

If the coin picks $Q_2$, the two swap roles. $Q_2$'s error in $Q_2(S_{t+1}, A^{\ast})$ has
nothing to do with why $Q_1$ chose $A^{\ast}$, so on average it is $q(S_{t+1}, A^{\ast})$, which is
at most the best value: no bias upwards. Ties in the choice of $A^{\ast}$ are settled at random,
as when acting.

It acts, epsilon-greedy, on the mean of the two tables, and the `QTable` it returns is that mean,
$\tfrac12 (Q_1 + Q_2)$: values on the scale of returns, to compare with other learners or
[planning](planning.md).

## When it fails

Each table is updated on about half the steps, so where there is no noise to mislead it, it learns
more slowly per step than Q-learning. Through the wind, with no luck in it at all, it needs more
episodes than Q-learning to find the 15-step way.

While the two tables disagree, the value one gives the other's best action is at most its own
best, so it tends to underestimate as it learns. With the default epsilon on the cliff it can keep
to the top row, as the [Learners](learners.md) comparison shows, because the cells along the edge,
seldom met once it keeps away, stay underestimated. A higher epsilon, which tries every action
often in both tables, gives the shortest way.

## Options

The settings of [Learning by acting](learning.md#settings), with the same defaults. The seed also
drives the coin. The initial value is that of both tables. By visits, each table counts its own
updates, so a value moves at 1 over the number of times that table has updated it. See
[`DoubleQLearning`](https://docs.rs/reinforcement/latest/reinforcement/struct.DoubleQLearning.html).
