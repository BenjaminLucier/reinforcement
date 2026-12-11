# Learning by acting

A learner plays episodes in an environment and learns, for every state and action it meets, how
much reward to expect from taking that action there and carrying on. That number is the
action's **value**, and the table of them is what learning returns. This chapter covers what the
learners share: what a value is, how one step updates it, how actions are chosen while learning,
and the settings. The [Learners](learners.md) chapter covers how they differ.

`RandomWalk` is the place to see values learned, because its true values are known. There is one
action, so nothing to decide: a value is the chance of the walk ending on the right.

```rust,ignore
{{#rustdoc_include ../../examples/learning.rs:values}}
```

```text
state 1: learned 0.151, true 0.167
state 2: learned 0.331, true 0.333
state 3: learned 0.475, true 0.500
state 4: learned 0.649, true 0.667
state 5: learned 0.818, true 0.833
```

## Values

A policy $\pi$ picks actions, and $\pi(a \mid s)$ is how likely it is to take action $a$ in
state $s$. The value of taking $a$ in $s$ and following $\pi$ after is the return to expect from
there, with the return $G_t$ as defined in [Time limits and recording](time-limits.md):

$$
q_\pi(s, a) = \mathbb{E}_\pi\left[ G_t \mid S_t = s, A_t = a \right]
$$

The return is the first reward plus the discounted return after it,
$G_t = R_{t+1} + \gamma G_{t+1}$. Taking the expectation of both sides, and writing the
expected return after the first step as the value of where it led, gives the **Bellman
equation**: a value is the reward to expect from one step plus the discounted value of the next
state and action.

$$
q_\pi(s, a) = \mathbb{E}_\pi\left[ R_{t+1} + \gamma \, q_\pi(S_{t+1}, A_{t+1})
  \mid S_t = s, A_t = a \right]
$$

This is what makes learning a step at a time possible: each step shows one sample of the
right-hand side.

The best policy is the one whose values are highest, and its values $q_{\ast}(s, a)$ are those of
acting at the best from the next step on:

$$
q_{\ast}(s, a) = \mathbb{E}\left[ R_{t+1} + \gamma \max_{a'} q_{\ast}(S_{t+1}, a')
  \mid S_t = s, A_t = a \right]
$$

Once $q_{\ast}$ is known, acting at the best is taking the action with the highest value in each
state. A learner doesn't know either function. It keeps an estimate $Q(s, a)$ for every state
and action it has met, in a `QTable`, and improves it from what it sees.

## One step's update

After each step, a learner moves the value of the action it took towards a **target**: what the
step showed the value to be. For Sarsa, the target is the reward plus the discounted value of the
action it takes next, a sample of the Bellman equation's right-hand side:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t)
  + \alpha \left[ R_{t+1} + \gamma \, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \right]
$$

The bracket is the **error** $\delta_t$: the target less the value before. The learning rate
$\alpha$ is how far the value moves: at 1 it jumps to the target, at 0.1 it goes a tenth of the
way. Learning from a target that itself uses the table's values is called **temporal-difference
learning**, and it lets a value learn from every step, before the episode is over.

The one-step learners differ only in the target. When the episode terminates, nothing follows
and the target is $R_{t+1}$ alone. When it is truncated, the target is the same as for a step
that goes on.

### The learning rate as an average

With $\alpha = 1/k$ on the $k$-th update of a value, the update is a running average. Write
$Q_k$ for the value after $k$ updates and $x_k$ for the $k$-th target. Then

$$
Q_k = Q_{k-1} + \frac{1}{k}\left( x_k - Q_{k-1} \right) = \frac{(k-1)\, Q_{k-1} + x_k}{k}.
$$

If $Q_{k-1}$ is the mean of the first $k - 1$ targets, $(k-1)\,Q_{k-1}$ is their sum, and the
right-hand side is the sum of all $k$ over $k$: their mean. The first update has $\alpha = 1$
and replaces the initial value. So $\alpha = 1/k$ makes each value the plain average of its
targets. That is `Schedule::InverseVisits`, which counts the updates of each state and action
separately. A constant $\alpha$ instead weighs recent targets more, which suits targets that
change as the policy improves.

## Choosing actions while learning

A learner that always took the action it values most would never find out about the others: an
action that looked bad once would never be tried again. So the learners are **epsilon-greedy**:
a random action $\varepsilon$ of the time, any of the $\lvert \mathcal{A}(s) \rvert$ listed as
likely as the others, and otherwise the action valued most. Under that rule, the chance of
taking $a$ in $s$ is

$$
\pi(a \mid s) =
\begin{cases}
1 - \varepsilon + \dfrac{\varepsilon}{\lvert \mathcal{A}(s) \rvert}
  & \text{if } a \text{ is the action valued most,} \\[2ex]
\dfrac{\varepsilon}{\lvert \mathcal{A}(s) \rvert} & \text{otherwise.}
\end{cases}
$$

When several actions tie for the highest value, they share the $1 - \varepsilon$ equally: while
learning, ties are settled at random, each tied action as likely as the others.

The table as a `Policy` acts differently. `QTable::act` takes the action with the highest value,
with no random moves, and gives a tie to the action listed first. A state never met has every
action at the initial value, so it gets the first action listed. That is how
[`evaluate`](evaluating.md) plays it.

## Settings

Every learner has these settings, set with `with_` methods and checked when learning starts. A
bad one is an `InvalidParameter` error, not a panic:

```rust,ignore
{{#rustdoc_include ../../examples/learning.rs:settings}}
```

| Setting | Symbol | Range | Default | Does |
|---|---|---|---|---|
| `with_learning_rate` | $\alpha$ | above 0, at most 1 | 0.1 | how far each update moves a value |
| `with_discount` | $\gamma$ | 0 to 1 | 1 | what a reward one step later is worth, next to one now |
| `with_epsilon` | $\varepsilon$ | 0 to 1 | 0.1 | how often to act at random while learning |
| `with_initial_value` | | finite | 0 | what an action is worth before it is tried |
| `with_episodes` | | at least 1 | 10,000 | how many episodes to learn from |
| `with_seed` | | any `u64` | 0 | the seed of the random actions |

`MonteCarlo`'s learning rate defaults to `Schedule::InverseVisits` instead. Learners with more
settings, such as `NStepSarsa`'s `with_steps`, list them on their own page.

```rust,ignore
{{#rustdoc_include ../../examples/learning.rs:invalid}}
```

**The discount.** With $\gamma = 1$ only the total counts, which suits episodes that always end,
as all the built-in ones do. Below 1, a reward $k$ steps away counts at $\gamma^k$, so sooner is
better, and the return stays finite even if an episode could go on for ever.

**The initial value.** Set above any return the environment can give, it makes every untried
action look better than those already tried, so each gets tried even with $\varepsilon = 0$.
This is called **optimistic initial values**.

**The seed.** The same settings and seed give the same table on every machine, if the
environment repeats itself too: the built-in ones do, for the same seed of their own.

## Schedules

The learning rate and epsilon each take a number or a `Schedule`, which changes the number from
one episode to the next. A number is `Schedule::Constant`. Episodes are counted from 0, and a
schedule's value holds for a whole episode.

| Schedule | Value in episode $k$ |
|---|---|
| `Constant(x)` | $x$ |
| `Linear { from, to, episodes }` | from $+$ (to $-$ from) $\cdot k /$ episodes, and to once $k \ge$ episodes |
| `Exponential { from, to, decay }` | to $+$ (from $-$ to) $\cdot$ decay$^k$ |
| `InverseVisits` | $1/n$, with $n$ the updates of this state and action so far, this one included |

A common use is to explore a lot at first and less as the values settle:

```rust,ignore
{{#rustdoc_include ../../examples/learning.rs:schedule}}
```

Both ends of a linear or exponential schedule are checked against the setting's range, a linear
one must take at least 1 episode, and a decay is from 0 to 1. `InverseVisits` is for a learning
rate only, and is refused as an epsilon.

## When it fails

- **Too many states.** The table has a row for every state met. A state with a real number in
  it, or a combination of many parts, has more states than episodes can visit: each is met once
  or never, and nothing generalizes from one to the next. That is the job of function
  approximation, which this crate doesn't do.
- **Too little exploring.** With $\varepsilon$ too low and no optimism, a learner can settle on
  the first way that works. Raise epsilon early with a schedule, or the initial value.
- **A learning rate that never settles.** With a constant $\alpha$, values keep moving with the
  luck of each episode. Lower it, let it fall with a schedule, or use `InverseVisits` where the
  environment doesn't change.
