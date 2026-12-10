---
code: [src/environments/taxi.rs, src/environments/grid.rs]
tests: [tests/taxi.rs]
---
# Taxi

Drive a taxi to a passenger, pick them up, and set them down where they want to go. From
Dietterich (2000), with the layout and rewards of Gymnasium's `Taxi-v3`.

## How it works
The grid has 5 rows and 5 columns, a few walls, and four landmarks. The state is the taxi's cell,
where the passenger is (at a landmark or in the taxi), and the landmark they want to go to. There
are six actions: a move in each of four directions, picking up and dropping off.

## Rules
- The landmarks are red at row 0, column 0; green at row 0, column 4; yellow at row 4, column 0;
  and blue at row 4, column 3.
- Walls stand to the right of column 1 in rows 0 and 1, and to the right of columns 0 and 2 in
  rows 3 and 4. A wall or an edge stops a move, which still costs 1.
- An episode starts with the taxi in a random cell, the passenger at a random landmark, and a
  destination that is a different landmark: 300 starts, each as likely. A fixed start can be set.
- Every step costs 1, except those below.
- Picking up where the passenger waits takes them on board. Anywhere else, or with them already
  on board, it costs 10 and changes nothing.
- Dropping off at the destination is worth 20 and terminates the episode.
- Dropping off at another landmark leaves the passenger there, to be picked up again.
- Dropping off with nobody on board, or away from a landmark, costs 10 and changes nothing.
- All six actions are listed in every state, and none once the passenger is delivered.
- The seed is 0 unless told otherwise. The same seed gives the same starts.

## Not obvious
There is no time limit. Gymnasium cuts an episode off after 200 steps. Wrap the taxi in
`TimeLimit` for the same.

The actions that cost 10 are listed like any other, as in Gymnasium, so that learning not to take
them is part of the problem. An environment of your own could leave them out of `actions`.

There are 500 states in all: 25 cells, 5 places for the passenger and 4 destinations. A hundred
of them have the passenger at the destination, which only happens at the end.

`QLearning` and `Sarsa` with the default settings deliver every passenger, with a mean return of
about 7.9 from random starts: a delivery takes about 13 steps. `Sarsa` with a learning rate of 0.5
does not settle, and leaves some passengers undelivered.
