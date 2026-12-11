# Evaluating

`evaluate` plays a policy for a number of episodes and reports how it did: the mean return, how
sure that mean is, the spread and range of the returns, and how long the episodes were. Use it to
check that learning worked, to compare learners or settings, and to compare a learned policy with
a rule of your own.

```rust,ignore
{{#rustdoc_include ../../examples/evaluating.rs:evaluate}}
```

```text
learned:  mean return 0.943 ± 0.003 over 10000 episodes, from -1.000 to 1.000, 3.5 steps on average
baseline: mean return 0.608 ± 0.008 over 10000 episodes, from -1.000 to 1.000, 3.5 steps on average
```

The policy plays as it is, with no random moves, and learns nothing from the games. The baseline
is any `Policy`: a type with one method, `act`, that picks one of the actions the environment
lists. Here it takes the first free cell:

```rust,ignore
{{#rustdoc_include ../../examples/evaluating.rs:baseline}}
```

A rule you already trust, or a simple one, is the bar a learned policy has to clear. Against an
opponent who plays at random, taking the first free cell already wins most games, and the learned
policy does better.

## The report

`evaluate` returns an `Evaluation`. Its `Display` is the one line printed above, which ends with
`, 12 truncated` say, where a time limit or the [cap on steps](#the-cap-on-steps) cut episodes
short.

| Field | Meaning |
|---|---|
| `episodes` | how many episodes were played |
| `mean_return` | the returns averaged: $\bar G = \frac{1}{N} \sum_i G^{(i)}$ |
| `standard_deviation` | how far the returns spread around their mean |
| `standard_error` | how far the mean might be from the policy's true mean |
| `lowest_return`, `highest_return` | the range of the returns |
| `mean_length` | the steps of an episode, averaged |
| `truncated` | how many episodes were cut short, by a time limit or the cap, rather than ending |

A return here is the rewards of an episode added up with no discount, whatever discount the
policy was learned with: it is what the policy got.

## How sure the mean is

With $N$ episodes and returns $G^{(1)}, \ldots, G^{(N)}$, the standard deviation is the sample
one, which divides by $N - 1$:

$$
s = \sqrt{\frac{1}{N - 1} \sum_{i=1}^{N} \left( G^{(i)} - \bar G \right)^2}
$$

The standard error is $s / \sqrt{N}$: roughly, the true mean is within two standard errors of
$\bar G$ in 95 runs out of 100. It shrinks with the square root of the episodes, so a hundred
times the episodes gives a tenth of the standard error:

```rust,ignore
{{#rustdoc_include ../../examples/evaluating.rs:luck}}
```

```text
100 hands:    mean return -0.140 ± 0.094 over 100 episodes, from -1.000 to 1.000, 1.8 steps on average
10,000 hands: mean return -0.073 ± 0.009 over 10000 episodes, from -1.000 to 1.000, 1.6 steps on average
```

`StickOn(17)` is another policy of your own, the dealer's rule:

```rust,ignore
{{#rustdoc_include ../../examples/evaluating.rs:stick_on}}
```

Before comparing two policies, check that their means differ by more than a few standard errors.
On an environment with no luck in it, such as `CliffWalking`, a policy plays the same episode
every time: a standard deviation of 0, and one episode is enough.

The spread is worked out as the returns come, by Welford's method, rather than from a sum of
squares, which loses the small differences between large returns. It uses only arithmetic and a
square root, so the same returns give the same report on every machine. With one episode the
standard deviation and the standard error are 0.

## The cap on steps

A learned table can send an agent round in a circle, early in learning or in states it rarely met,
and then the episode never ends. So `evaluate` cuts an episode short once it reaches 10,000 steps,
and counts it in `truncated`. That is far more steps than an episode of the environments in this
crate takes, and few enough that a policy that loops costs a moment. `Evaluator` sets another cap:

```rust,ignore
{{#rustdoc_include ../../examples/evaluating.rs:loop}}
```

```text
default cap: mean return -10000.000 ± 0.000 over 1 episode, from -10000.000 to -10000.000, 10000.0 steps on average, 1 truncated
cap of 100:  mean return -100.000 ± 0.000 over 1 episode, from -100.000 to -100.000, 100.0 steps on average, 1 truncated
```

An episode cut short counts towards the mean with the rewards it got, so a loop drags the mean
down, or up where its steps pay. Read `truncated` before trusting the mean. An episode that ends of
its own accord on the last step allowed counts as ended, as with a `TimeLimit`. Where the
environment is already wrapped in a `TimeLimit`, the shorter of the two cuts the episode, and it
is counted once.

`evaluate(&policy, &mut environment, episodes)` is `Evaluator::new().evaluate(&policy, &mut
environment, episodes)`, with the default cap.

## When it misleads

- **The environment carries on.** Its random numbers continue from where learning left them, so
  for `TicTacToe` the games played are new ones, not the ones learned from. To evaluate on the
  same games every time, evaluate on a fresh environment with a seed of its own, as
  `Blackjack::new().with_seed(1)`.
- **A policy that loops.** Its episodes run to the cap, 10,000 steps unless `Evaluator` sets
  another, and their rewards count towards the mean like any other. Read `truncated`; for a limit
  that suits the environment, such as 200 steps for `Taxi`, use a `TimeLimit` or a lower cap.
- **A mean hides the spread.** Two policies can have the same mean, one steady and one that
  sometimes loses badly. The range and standard deviation show that; for every return, evaluate
  through a [`Recorder`](time-limits.md#recording).

`evaluate` refuses 0 episodes with `InvalidParameter`, a state where the episode isn't over and
no action is listed or chosen with `NoActions`, and a reward that isn't finite with
`NonFiniteReward`. `Evaluator` also refuses a cap of 0 steps with `InvalidParameter`.

## Options

`Evaluator` holds the one setting; `evaluate` uses its default.

| Setting | Default | Does |
|---|---|---|
| `with_max_steps` | 10,000 | the most steps an episode may take before it is cut short and counted in `truncated`; at least 1 |
