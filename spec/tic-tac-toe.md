---
code: [src/environments.rs, src/environments/tic_tac_toe.rs]
tests: [tests/tic_tac_toe.rs]
---
# Tic-tac-toe

Tic-tac-toe against an opponent who plays at random, as an environment.

## How it works
The agent plays X and moves first. The state is the board, nine cells numbered 0 to 8 from the top
left, row by row. An action is the number of a free cell. A step marks the agent's cell and then a
free cell at random for the opponent.

## Rules
- A win is worth 1, a loss -1, and a draw or any move that doesn't end the game 0.
- The game is over when someone has three in a line or no cell is free. A finished board has no
  actions.
- If the agent's move ends the game, the opponent doesn't reply.
- Actions are listed lowest cell first.
- The opponent's seed is 0 unless told otherwise. The same seed gives the same replies to the same
  moves.
- A reset clears the board but not the opponent's random numbers, so the next game differs.
- Playing a taken cell, a cell off the board, or on after the game is over panics.
- A board prints as three rows of `X`, `O` and `.`.

## Not obvious
The opponent is part of the environment, so a learner sees a one-player game. `Sarsa`,
`QLearning` or `ExpectedSarsa` with defaults and 50,000 episodes gets a mean return of about
0.97, where taking the first free cell gets about 0.6.

Against a random opponent the best play wins nearly every game, which is not how to play someone
good. There is no self-play or stronger opponent yet.

A bad move panics rather than returning an error, to keep `step` free of a `Result` that every
environment and algorithm would have to carry. The algorithms never make one.
