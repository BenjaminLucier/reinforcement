---
code: [src/double_q_learning.rs, src/agent.rs, src/tabular.rs]
tests: [tests/double_q_learning.rs]
---
# Double Q-learning

Two tables, each learning from the other's value of its own best action: van Hasselt's double
Q-learning (2010), as in Sutton and Barto, 2nd edition section 6.7.

## How it works
Q-learning learns from the highest value in the next state. Where those values are estimates
with noise in them, the highest is more often one that came out too high than too low, so the
values learned come out too high, and it can prefer a way that only looks good: the maximization
bias.

`DoubleQLearning` keeps two tables, Q1 and Q2. It chooses its actions as Q-learning does, a random
one epsilon of the time and otherwise the one valued most, on the two tables together. After each
step a fair coin picks one of them to update. To update Q1, it takes the action Q1 values most in
the next state, and learns from the reward plus the discounted value Q2 gives that action:
`Q1(s, a) += rate × (r + discount × Q2(s′, argmax Q1(s′, ·)) − Q1(s, a))`. Updating Q2 is the
mirror. The table that picks the action and the table that values it don't share their luck, so
the value isn't pulled up by the pick.

What it shows and returns is one `QTable`, the mean of the two, which is also what it chooses by
while learning. Acting greedily on the mean picks the same actions as on the sum, but the mean is
on the scale of returns, so its values compare with those of the other learners and of
`ValueIteration`.

`agent` returns an `Agent` the caller drives a step at a time: see
[Step-wise learning](step-wise.md). `learn` is that agent driven through the environment, so the
two give the same table for the same settings, seed and steps.

## Rules
- The settings, their checks and their defaults are those of `QLearning`.
- Actions are chosen on the mean of the two tables, which picks the same actions as their sum:
  epsilon of the time at random, otherwise the one valued most, ties settled at random.
- Each call that learns, `step`, `terminate` or `truncate`, updates one table, picked by a coin:
  the first on a draw of 0 from the crate's own random numbers, the second on 1.
- The random numbers of a step, in order: the coin, then one for each tie met while the picked
  table picks its best action in the next state, then those of choosing the next action. Ties in
  the pick are settled as ties are when choosing: each tied action as likely as the others, a
  number drawn at each tie, none if there is no tie. `terminate` draws the coin alone.
- The next action is chosen after the update, as `QLearning` does.
- A terminated episode: the last update learns from the reward alone. A truncated one: from the
  reward plus the discounted value, in the other table, of the action the picked table values
  most in the state it stopped in, as a step would. An action is still chosen there and dropped,
  as for `QLearning`.
- The table shown by `table`, and given by `into_table` and `learn`, is the mean of the two, each
  value computed as half of one plus half of the other. A pair only one table has updated counts
  in the other at the initial value. A pair neither has updated is worth the initial value. A
  state is in the table once either table has a value there.
- By visits, each table counts its own updates: a value moves at 1 over the number of times that
  table has updated it, so each table's value is the plain average of what it learned from.
- The same settings and seed give the same table on every machine, if the environment repeats
  itself too.
- A refused call changes nothing: no coin is tossed and no number drawn.

## Not obvious
The mean table is kept up to date alongside the two, so `table` can hand out a reference. Only
the value updated can change, so each update rewrites that one entry of the mean. The cost is a
third table, and a count of visits for each of the two.

Half of one plus half of the other is the sum halved exactly, short of numbers too small to be
normal, and it can't overflow where the sum would. Halving keeps the order of the values, so the
mean chooses as the sum does.

Visits are counted per table, not per pair across both. With one count shared, a table updated
on the 1st and 3rd visits would move at 1 and then a third, and its value would weigh what it
learned from unevenly. Counted per table, it moves at 1 and then a half: the average of the two.

The maximization bias, in the book's example 6.7: from A, right ends the episode with nothing,
and left leads to B with nothing, where each of 10 actions ends it with a reward drawn from a
normal distribution with a mean of -0.1. Left is worth -0.1 and right 0. With a learning rate of
0.1, an epsilon of 0.1 and no discount, over 1,000 runs of 300 episodes, the share that went left
from A:

| Episodes | `QLearning` | `DoubleQLearning` |
|---|---|---|
| 0 | 0.51 | 0.51 |
| 10 | 0.88 | 0.42 |
| 20 | 0.95 | 0.25 |
| 50 | 0.79 | 0.14 |
| 100 | 0.46 | 0.08 |
| 10 to 49, averaged | 0.89 | 0.22 |
| 250 to 299, averaged | 0.128 | 0.068 |

Epsilon alone goes left 5% of the time. At first both tables value left and right at 0, a tie,
so both learners start at a coin's toss. The test's normal distribution is twelve uniform
numbers added up, less 6.

Where nothing misleads it, it learns more slowly per step: each table is updated half as often
as Q-learning's one. Through the wind under a limit of 1,000, with a learning rate of a half,
after 200 episodes on seeds 0 to 9, Q-learning's policy takes the 15-step way on every seed,
after 7,781 to 7,911 steps. Double Q-learning takes 9,672 to 13,409 steps, and its policy takes
the 15-step way on 1 seed, 16 to 18 steps on 7, and doesn't reach the goal on 2.

With an epsilon of a half and a learning rate of a half, after 1,000 episodes, it learns the
values value iteration works out along the best way, exactly: -15 from the start through the
wind and -13 on the cliff. Its values, like Q-learning's, don't depend on epsilon, and half the
actions at random try every action often enough for both tables. With the default epsilon of 0.1
on the cliff, after 2,000 episodes on seeds 0 to 4, it values the start at -17 and goes along the
top row, where Q-learning values it at -13; initial values of -30 and -200 give the same. The
likely cause: while the two tables disagree, the value one gives the other's best action is at
most its own best, so double Q-learning underestimates as it learns, and the states along the
edge, seldom met once it keeps to the top row, stay underestimated.

Double SARSA and double expected SARSA, the book's other doubled methods, are not here.
