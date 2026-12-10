---
code: [src/bandits.rs, src/bandits/epsilon_greedy.rs, src/bandits/ucb1.rs, src/bandits/thompson_sampling.rs, src/bandits/bernoulli_arms.rs, src/bandits/sample.rs]
tests: [tests/bandits.rs]
---
# Bandits

Choosing which of a few arms to pull, learned from what each pull pays: epsilon-greedy and
optimistic initial values from Sutton and Barto, chapter 2, UCB1 from Auer, Cesa-Bianchi and
Fischer, 2002, and Thompson sampling with a beta for each arm.

## How it works
A bandit has a number of arms and no state. It is asked which arm to pull next, and told what an
arm paid. The caller pulls the arm however it likes, so there is no environment and no loop of the
crate's own. The bandit keeps a mean and a count of pulls for each arm.

`EpsilonGreedy` pulls a random arm epsilon of the time, and otherwise the arm with the highest
mean. A mean is the plain average of the arm's rewards, or with a step size, moved that share of
the way to each new reward.

`Ucb1` pulls each arm once, then the arm with the highest mean plus c times the square root of
ln t over n, where n is the arm's pulls and t all the pulls. An arm pulled little gets more benefit
of the doubt.

`ThompsonSampling` keeps a Beta(alpha, beta) for each arm's chance of paying. To choose, it draws
a chance from each arm's beta and pulls the arm whose draw is highest. A reward r adds r to alpha
and 1 - r to beta.

`BernoulliArms` are arms to try them on: each pays 1 with its own chance and 0 otherwise, and says
what pulling an arm loses on average against the best, its regret.

## Rules
- Arms are numbered from 0. No arms panics.
- Updates need not follow selects. Several selects can come before an update, and an update can
  be for an arm that wasn't selected. Only updates count as pulls.
- An update for an arm out of range is refused, as is a reward that is NaN or infinite. Thompson
  sampling refuses a reward below 0 or above 1. A refused update changes nothing.
- A setting out of range panics when it is set: an epsilon outside 0 to 1 or by visits, a step size
  not above 0 and at most 1, an initial value that isn't finite, a negative or non-finite
  exploration constant, a prior shape that isn't a finite number above 0.
- The best arm is the one with the highest mean among those pulled, with ties to the lowest. Arm 0
  if none was pulled.
- `EpsilonGreedy` defaults to an epsilon of 0.1, plain averages, an initial value of 0 and a seed
  of 0. Epsilon is a number or a schedule, which counts selects in place of episodes. A random
  pull may be of any arm, the best included. Greedy ties are settled at random.
- Without a step size the first reward replaces the initial value. With one, the initial value's
  weight is multiplied by 1 less the step size each pull.
- `Ucb1`'s exploration constant defaults to the square root of 2. It pulls the lowest arm never
  pulled first, and ties go to the lowest arm. It draws no random numbers, so it selects the same
  arm until it is updated. An arm never pulled has a mean of 0.
- `ThompsonSampling` defaults to a Beta(1, 1) prior and a seed of 0. Its mean is
  alpha / (alpha + beta), so an arm never pulled has the prior's mean.
- The same settings, seed and calls give the same arms on every machine.

## Not obvious
Settings panic where the tabular methods return an error, because there is no step where an error
could go: `select` can't fail, and a check at every select would make each caller handle an error
that can only be a mistake in their code. Rewards come from outside, so they are refused with an
error.

A bandit is not a `Learn` and a `Policy`, as the tabular methods are. Those run their own loop
against an environment. A bandit's pulls happen somewhere else, often in a web request, so it is
asked and told.

`libm` is the second dependency because Rust's `ln`, `exp` and `powf` may give different last
digits on different platforms, and UCB1's bound and the samplers behind Thompson sampling need
them. A last digit can flip which of two arms is higher, and from there every later arm differs.
`libm` computes them in plain Rust, the same everywhere. Square roots and arithmetic are already
exact. The tabular methods need no such function, so they are unchanged.

Thompson sampling draws from a beta as two gamma draws, each as a share of their sum. A gamma draw
is Marsaglia and Tsang's method, built on normal draws by Marsaglia's polar method. A shape below
1, which a prior can have, draws for the shape plus 1 and multiplies by a uniform draw to the power
of one over the shape. With shapes far below 1 both gamma draws can come out as 0. The beta is then
all but certain to be near 0 or 1, so it is 1 with chance alpha / (alpha + beta) and 0 otherwise.

UCB1 is greedy with an exploration constant of 0, but only after each arm has been pulled once.

Optimistic initial values work best with a step size, as in the book. With plain averages the
first reward wipes the initial value out, so each arm is pulled once and no more for it.

On arms paying with chances 0.2, 0.5 and 0.7, and on a closer pair of 0.45 and 0.55, with default
settings, averaged over 10 seeds, the regret per pull was:

| Arms             | Pulls  | Epsilon-greedy | UCB1   | Thompson sampling |
| ---------------- | ------ | -------------- | ------ | ----------------- |
| 0.2, 0.5, 0.7    | 1,000  | 0.0417         | 0.0393 | 0.0117            |
| 0.2, 0.5, 0.7    | 10,000 | 0.0258         | 0.0091 | 0.0018            |
| 0.45, 0.55       | 1,000  | 0.0099         | 0.0263 | 0.0096            |
| 0.45, 0.55       | 10,000 | 0.0056         | 0.0095 | 0.0017            |

Thompson sampling did best on both. Epsilon-greedy's regret stops falling at about epsilon times
the average gap to the best arm, since it keeps pulling at random, 0.025 on the first arms and
0.005 on the pair. UCB1 keeps falling, but on the close pair slowly: its bound shrinks with the
square root of the pulls, and the gap is small. These are a few seeds on two problems, so the tests
don't hold the algorithms to an order.
