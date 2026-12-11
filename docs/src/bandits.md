# Bandits

A multi-armed bandit is the simplest learning problem with a choice in it: several arms, each
paying a reward from its own distribution, and nothing to go on but what the arms have paid so
far. There is no state and no episode, only one pull after another. The question is which arm to
pull next, trading pulling the arm that looks best against trying the others to find out more.
Reach for a bandit to choose among a few options as results come in: page layouts, prices, ads or
treatments.

The bandits are in `reinforcement::bandits`, and they are **asked and told**: `select` returns the
arm to pull, the caller pulls it however it likes, in a web request or a simulation, and `update`
tells the bandit what it paid. There is no environment and no loop of the crate's own.

```rust,ignore
{{#rustdoc_include ../../examples/bandits.rs:run}}
```

`BernoulliArms` are arms to try a bandit on: each pays 1 with its own chance and 0 otherwise.
Here three arms pay with chances 0.2, 0.5 and 0.7. Each of the three bandits pulls them 1,000
times:

```rust,ignore
{{#rustdoc_include ../../examples/bandits.rs:compare}}
```

```text
regret over 1,000 pulls: [123.8, 42.8, 3.3]
Thompson sampling pulled the best arm 991 times
```

## Regret

With $\mu_k$ the mean reward of arm $k$ and $\mu^{\ast}$ the highest, pulling arm $k$
loses $\mu^{\ast} - \mu_k$ on average against pulling the best. Added up over the pulls
$A_1, \ldots, A_n$, that is the **regret**,

$$
\text{regret}_n = \sum_{i=1}^{n} \left( \mu^{\ast} - \mu_{A_i} \right),
$$

the usual measure of a bandit. `BernoulliArms::regret` gives one pull's share. Pulling at random
here would lose $0.7 - \tfrac13(0.2 + 0.5 + 0.7) \approx 0.233$ a pull, 233 over 1,000. All three
lose far less, and in this run Thompson sampling least. A run on other arms or another seed can
order them differently.

## Epsilon-greedy

`EpsilonGreedy` pulls a random arm $\varepsilon$ of the time, any of them as likely, and otherwise
the arm with the highest mean, with ties settled at random. After arm $k$ pays $r$ on its $n$-th
pull, its mean moves towards $r$:

$$
\hat\mu_k \leftarrow \hat\mu_k + \frac{1}{n} \left( r - \hat\mu_k \right)
$$

which keeps it the plain average of the arm's rewards, as the learning rate $1/k$ does in
[Learning by acting](learning.md#the-learning-rate-as-an-average). With `with_step_size(c)` the
$1/n$ is a constant $c$ instead, which weighs recent rewards more and follows arms that drift.

It never stops pulling at random, so its regret keeps growing by about $\varepsilon$ times the
average gap to the best arm on every pull. A `Schedule` for epsilon, counting selects in place of
episodes, lets it explore less over time.

## UCB1

`Ucb1` (Auer, Cesa-Bianchi and Fischer, 2002) pulls each arm once, then always the arm whose mean
could most plausibly be the highest: the one with the highest upper bound

$$
\hat\mu_k + c \sqrt{\frac{\ln t}{n_k}},
$$

with $n_k$ the arm's pulls, $t$ all the pulls, and $c$ the exploration constant, $\sqrt 2$ by
default. The less an arm has been pulled, the wider its bound, so an arm that was unlucky early
gets pulled again. Ties go to the lowest arm. It draws no random numbers, so it selects the same
arm again until it is updated.

## Thompson sampling

`ThompsonSampling` is for rewards from 0 to 1. It keeps a belief about each arm's chance of paying,
a Beta($\alpha_k$, $\beta_k$) distribution, starting from the prior Beta(1, 1), where every chance
is as likely as any other. A reward $r$ adds $r$ to the arm's $\alpha_k$ and $1 - r$ to its
$\beta_k$, so a 1 counts as a success and a 0 as a failure. To select, it draws one chance for each
arm from its beta and pulls the arm whose draw is highest.

So each arm is pulled as often as it is likely to be the best: an arm that has paid well has a
beta near its true chance, and one that hasn't been pulled much has a wide beta that sometimes
draws high. The mean of an arm is $\alpha_k / (\alpha_k + \beta_k)$, which with the default prior
is $(s + 1)/(n + 2)$ after $n$ pulls that paid $s$. `posterior` gives the two numbers.

## Logged rewards

Updates need not follow selects one for one. Several selects may come before any update, as when
pulls run side by side, and an update may be for an arm the bandit didn't select, as when learning
from rewards logged before:

```rust,ignore
{{#rustdoc_include ../../examples/bandits.rs:logged}}
```

Only updates count as pulls. `pulls` and `mean` give an arm's count and mean, and `best` the arm
with the highest mean among those pulled, or arm 0 if none has been.

## When they fail

- **Arms that change.** Plain averages are slow to follow an arm whose rewards drift. Give
  `EpsilonGreedy` a step size. UCB1 and Thompson sampling assume arms that don't change.
- **Rewards outside 0 to 1.** Thompson sampling refuses them with `InvalidParameter`. Scale them,
  or use another bandit.
- **Context.** When the best arm depends on who is asking, a bandit that ignores it learns only
  the best arm on average. A state that changes with the choices is a full reinforcement learning
  problem: model it as an [environment](environments.md).

## Options

| Bandit | Setting | Default | Does |
|---|---|---|---|
| `EpsilonGreedy` | `with_epsilon` | 0.1 | how often to pull a random arm: a number or a `Schedule` over selects |
| | `with_step_size` | none (plain averages) | a constant share to move a mean towards each reward |
| | `with_initial_value` | 0 | each arm's mean before its first reward |
| | `with_seed` | 0 | the seed of the random pulls and ties |
| `Ucb1` | `with_exploration` | $\sqrt 2$ | $c$: how much the bound widens for arms pulled less |
| `ThompsonSampling` | `with_prior` | (1, 1) | each arm's Beta($\alpha$, $\beta$) before its first reward |
| | `with_seed` | 0 | the seed of the draws |

Unlike the learners, a bandit's settings are checked when set, and a bad one panics: `select` has
no way to return an error, and a check on every select would make each caller handle an error that
can only be a mistake in their code. Rewards come from outside, so `update` refuses a bad one with
an error: an arm that isn't one of the bandit's (`InvalidParameter`), or a reward that isn't finite
(`NonFiniteReward`). The same settings, seed and calls give the same arms on every machine. See
[the `bandits` module](https://docs.rs/reinforcement/latest/reinforcement/bandits/index.html).

Optimistic initial values work best with a step size: with plain averages the first reward
replaces the initial value, so each arm is pulled once for it and no more.
