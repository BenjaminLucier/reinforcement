---
code: [src/environments/cliff_walking.rs, src/environments/grid.rs]
tests: [tests/cliff_walking.rs]
---
# Cliff walking

Walk along the top of a cliff to the far end without falling off. From Sutton and Barto,
Example 6.6.

## How it works
The grid has 4 rows and 12 columns. The agent starts in the bottom left corner, and the goal is
the bottom right. The ten cells of the bottom row between them are the cliff. The state is the
agent's cell, and an action is one of four directions.

## Rules
- Row 0 is the top row and column 0 the leftmost. The start is row 3, column 0, and the goal is
  row 3, column 11.
- Every step costs 1.
- A move into a wall leaves the agent where it is, and still costs 1.
- A step onto the cliff costs 100 and puts the agent back at the start. The episode goes on.
- Reaching the goal terminates the episode. The goal has no actions.
- Nothing is random.

## Not obvious
The shortest way is up one, along the row above the cliff, and down: 13 steps. The way round by
the top row takes 17.

`QLearning` learns the shortest way. `Sarsa` and `ExpectedSarsa` with the default settings learn a
way one row further from the edge, in 15 steps. They learn the values of acting with one move in
ten at random, and next to the edge such a move can cost 100.

A learned table's own way can go round in a loop early in learning, which never ends an episode.
`evaluate` cuts such an episode short at its cap of 10,000 steps; a `TimeLimit` of 100 cuts it
sooner.

`Sarsa` with a learning rate of 0.5, as in the book, gives a way that differs from seed to seed,
sometimes one that loops. `ExpectedSarsa` gives the same 15 steps at either rate.
