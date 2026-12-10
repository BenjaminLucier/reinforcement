---
code: [src/environments/random_walk.rs]
tests: [tests/random_walk.rs]
---
# Random walk

A walk along a row of states that steps left or right at random, with nothing to decide. From
Sutton and Barto, Example 6.2.

## How it works
The states are numbered from 1, left to right. Beyond them are two ends: state 0 on the left and
one past the last state on the right. The walk starts in the middle, and each step goes one state
left or right with equal chance. There is one action, `()`.

## Rules
- There are 5 states unless told otherwise, and at least 1. Setting 0 panics.
- The start is the middle state, or the one left of the middle if there is an even number.
- Reaching the right end is worth 1. Reaching the left end is worth 0 unless told otherwise. No
  other step is worth anything.
- Reaching either end terminates the episode. The ends have no actions.
- The seed is 0 unless told otherwise. The same seed gives the same walks.
- A reset puts the walk back in the middle but not its random numbers, so the next walk differs.
- `value` gives what a state is really worth: it rises evenly from the left end's reward to 1. For
  five states that is 1/6, 2/6, 3/6, 4/6 and 5/6. At the ends and beyond it is 0.

## Not obvious
There is no policy to learn here. With one action, `Sarsa`, `QLearning` and `ExpectedSarsa` are
the same method and learn what each state is worth, which is what the book calls TD(0). They give
the same table for the same seed.

It is a test of how well values are learned, since the true ones are known. With a learning rate
falling from 0.1 to 0.002 over 8,000 episodes, all five values come within 0.03.

The book's Example 7.1 is the same walk with 19 states and a left end worth -1, where the true
values run from -0.9 to 0.9.
