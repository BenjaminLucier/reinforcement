---
code: [src/environments/windy_gridworld.rs, src/environments/grid.rs]
tests: [tests/windy_gridworld.rs]
---
# Windy gridworld

Cross a grid to a goal through a wind that blows the agent upwards. From Sutton and Barto,
Example 6.5.

## How it works
The grid has 7 rows and 10 columns. The agent starts at the left of the middle row, and the goal
is in the same row, seven columns on. The state is the agent's cell, and an action is one of four
directions. In the middle columns a wind blows a move upwards.

## Rules
- Row 0 is the top row and column 0 the leftmost. The start is row 3, column 0, and the goal is
  row 3, column 7.
- The wind in columns 0 to 9 is 0, 0, 0, 1, 1, 1, 2, 2, 1, 0.
- A move ends that many cells higher, going by the wind of the column it leaves.
- Every step costs 1.
- The edges stop the agent. The move and the wind are added up first, so a move down against the
  bottom edge and a wind of 1 leave the agent in its row.
- Reaching the goal terminates the episode. The goal has no actions.
- Nothing is random.

## Not obvious
The shortest way takes 15 steps: nine to the right, which the wind carries along the top edge,
four down the last column, and two to the left, the second of which the wind lifts onto the goal.

Adding the move and the wind before the edges apply is how the published solutions to the book do
it. Applying the edge to the move first would let the wind lift a move down from the bottom row.

Only the four moves of the book's main example are here, not the eight king's moves of its
exercises.

`QLearning` with a learning rate of 1 values the start at exactly -15. `Sarsa` with a learning
rate of 0.5 learns a 15-step way as well.
