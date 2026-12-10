---
code: [src/environments/frozen_lake.rs, src/environments/grid.rs]
tests: [tests/frozen_lake.rs]
---
# Frozen lake

Cross a frozen lake to a goal without falling through a hole, on ice too slippery to be sure of a
step.

## How it works
The lake is a grid of ice, holes and a goal. The state is the agent's cell, and an action is one
of four directions. On slippery ice a move goes where it was aimed, or a quarter turn to either
side, each a third of the time.

## Rules
- The small lake is 4 by 4, with the start at row 0, column 0, the goal at row 3, column 3, and
  holes at (1, 1), (1, 3), (2, 3) and (3, 0). The large one is 8 by 8 with ten holes.
- The ice is slippery unless told otherwise. On firm ice a move goes where it was aimed.
- A move never goes backwards.
- The edges stop the agent.
- Reaching a goal is worth 1. No other step is worth anything.
- Reaching a goal or a hole terminates the episode. Neither has any actions.
- The seed is 0 unless told otherwise. The same seed gives the same slips for the same moves.
- A reset puts the agent back at the start but not the random numbers.
- A lake can be made from a string for each row, of the letters S, F, H and G. No rows, rows of
  different lengths, another letter, no start, more than one start, or no goal is refused.

## Not obvious
There is no time limit. Gymnasium, whose lakes these are, cuts the small one off after 100 steps
and the large one after 200. Wrap the lake in `TimeLimit` for the same.

On firm ice the shortest way takes 6 steps. On slippery ice the best way is the one that keeps a
slip from landing in a hole, which often means aiming at an edge. With 100 steps allowed, the best
there is crosses about 74 times in 100, and `Sarsa`, `QLearning` and `ExpectedSarsa` all get to
between 72 and 74. On the large lake `QLearning` gets across about 79 times in 100.

Every step but the last is worth nothing, so with a discount of 1 and values starting at 0 there
is nothing to tell a short way from a long one. A discount a little below 1 does.
