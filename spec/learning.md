---
code: [src/environment.rs, src/learn.rs, src/policy.rs, src/q_table.rs, src/tabular.rs, src/sarsa.rs, src/q_learning.rs, src/expected_sarsa.rs, src/schedule.rs, src/environments/time_limit.rs, src/random.rs, src/error.rs]
tests: [tests/sarsa.rs, tests/q_learning.rs, tests/expected_sarsa.rs, tests/time_limit.rs, tests/schedules.rs]
---
# Learning

An algorithm learns by acting in an environment, and returns a policy that picks actions.

## How it works
An environment has a state, lists the actions that can be taken in it, and answers an action with
a reward, the next state and, if the step ended the episode, how. An episode runs from a reset
until then.

An episode ends in one of two ways. It is terminated when it reaches an ending of its own, such
as a game won. It is truncated when it is cut short from outside. `TimeLimit` wraps an
environment and truncates its episodes after a number of steps.

`Sarsa` keeps a value for every state and action it meets: the reward it expects from taking the
action there and carrying on. While learning it mostly takes the action it values most, and
sometimes a random one. After each step it moves the value of what it just did towards the reward
it got plus the value of what it will do next.

`QLearning` works the same way, except for what it learns from: the reward it got plus the value
of the best action in the next state, whichever action it goes on to take.

`DynaQ` learns as `QLearning` does and replays steps it remembers: see [Dyna-Q](dyna-q.md).
`NStepSarsa` learns from the next n rewards before the value it reaches: see
[n-step SARSA](n-step-sarsa.md). `SarsaLambda` and `QLambda` learn as `Sarsa` and `QLearning` do
and pass each update back to the actions taken before it in the episode: see
[Eligibility traces](eligibility-traces.md). `DoubleQLearning` learns as `QLearning` does with
two tables, each learning from the other's value of its own best action: see
[Double Q-learning](double-q-learning.md). `MonteCarlo` learns from whole episodes instead, once
each is over: see [Monte Carlo](monte-carlo.md).

`ExpectedSarsa` learns from the reward it got plus the average value of the next state's actions,
each counted as often as it would be taken there: the best one most of the time, and any of them
when the action is random.

Epsilon and the learning rate are each a number, or a schedule that changes the number from one
episode to the next. Values start at an initial value, which is 0 unless set.

What they return is the table of values. As a policy, the table takes the action valued most.

`Sarsa`, `QLearning`, `ExpectedSarsa`, `NStepSarsa`, `DynaQ`, `SarsaLambda`, `QLambda` and
`DoubleQLearning` can also learn without an environment, from steps the caller takes one at a
time: see [Step-wise learning](step-wise.md). `learn` is that, run against an environment.

## Rules
- Settings are checked when learning starts, not when they are set. The learning rate is above 0
  and at most 1, the discount and epsilon are from 0 to 1, and there is at least one episode.
- The defaults are 10,000 episodes, a learning rate of 0.1, a discount of 1, an epsilon of 0.1, an
  initial value of 0 and a seed of 0.
- A schedule is constant, linear, exponential or by visits. Episodes are counted from 0.
  - Linear starts at `from`, moves evenly, reaches `to` after `episodes` episodes and stays there.
  - Exponential starts at `from` and after each episode is `decay` times as far from `to`.
  - By visits is 1 over the number of times the action was taken in the state, this time
    included. It is for the learning rate only, and is refused as an epsilon.
- A schedule's value holds for a whole episode. A number is a constant schedule.
- Every value a schedule takes must be in the setting's range: both ends of a linear or
  exponential one are checked. A linear schedule takes at least 1 episode, and a decay is from 0
  to 1.
- The initial value must be finite.
- The same settings and seed give the same table on every machine, if the environment repeats
  itself too.
- While learning, actions with the same value are each as likely to be taken.
- `Sarsa` learns from the value of the action really taken next, random or not. `QLearning` learns
  from the highest value among the next state's actions. `ExpectedSarsa` learns from epsilon
  times their mean plus the rest times the highest.
- With an epsilon of 0, `ExpectedSarsa` gives the same table as `QLearning`.
- `Sarsa`, `QLearning` and `ExpectedSarsa` have the same settings, defaults and checks.
- The last step of a terminated episode is learned from its reward alone.
- The last step of a truncated episode is learned from like any other step: from its reward plus
  the value of the state it stopped in. No action is taken there.
- `TimeLimit` truncates on the step that reaches its limit, unless that step terminated the
  episode. A reset starts its count again. A limit of 0 panics.
- A state where the episode isn't over and no action is listed is refused.
- A reward that is NaN or infinite is refused.
- What was never tried is worth the initial value.
- The table's policy gives ties to the action listed first, so a state never met gets the first
  action. With no actions it gives none.
- States and actions must be usable as keys, or learning doesn't compile.

## Not obvious
There is no limit on the steps in an episode unless the environment has one, so an environment
that never ends an episode hangs learning. `TimeLimit` is the way to give it one.

Telling the two endings apart matters because a cut-off says nothing about what the state is
worth. With a reward of 1 a step for ever and a discount of 0.5, a state is worth 2. Cut off after
five steps, all three methods still learn 2. Were the cut-off taken for an ending they would learn
5/3.

A time limit only leaves values unchanged if nothing depends on how many steps are left. Where
something does, the count belongs in the state and running out is a terminated episode.

An initial value above any return the environment can give makes every untried action look
better than the tried ones, so each gets tried even with an epsilon of 0. With four arms paying
different amounts and no random actions, starting at 0 sticks with whichever arm was pulled first,
and starting at 5 finds the best arm every time.

A learning rate by visits makes a value the plain average of what was seen, which is right when
the environment doesn't change and slow to follow one that does. Its count is of the action in
the state, not of episodes.

An exponential schedule is worked out by repeated multiplying, not with `powi`, so that it gives
the same value on every machine.

With a fixed epsilon, SARSA learns the values of the policy it follows, random
actions included, so it learns to keep away from moves that are only good
if no slip follows. Q-learning's values are those of always taking the best action, so they don't
depend on epsilon. In a corridor of four squares where half the moves are random, Q-learning
values the first step towards the exit at -3, the cost of the shortest way. Acting that way
really costs 127/27, about 4.7. Expected SARSA learns -4.704, and SARSA values that swing around
it: -3.9 after one run with the default learning rate.

Expected SARSA learns the same values as SARSA with less noise, because it averages over the next
action where SARSA takes the one that came up. Where the environment itself has no luck, as in
the corridor, that leaves no noise at all, so a learning rate of 1 gives exact values. SARSA with
a learning rate of 1 there gives values that differ by 14 from one seed to another.

Q-learning and expected SARSA choose their next action after the update and SARSA before, as in
the textbooks. It only matters when a step leads back to the state it left.

On tic-tac-toe the three do equally well, about 0.97 to 0.98. The opponent is random and no move is
punished much more than another, so the safe way and the best way are nearly the same.

The random numbers are the crate's own SplitMix64, as in recommend, to keep the results the same
across machines and versions without depending on `rand`.
