---
code: [src/model.rs, src/plan.rs, src/planning.rs, src/value_iteration.rs, src/policy_iteration.rs, src/error.rs, src/environments/cliff_walking.rs, src/environments/windy_gridworld.rs, src/environments/frozen_lake.rs, src/environments/taxi.rs, src/environments/random_walk.rs]
tests: [tests/planning.rs]
---
# Planning

Where the rules of an environment are known, the best way to act can be worked out from them,
without acting.

## How it works
A model is an environment whose rules can be read: it lists every state, and for each action in
each state, where it can lead, how likely that is and what it is worth. A state with no actions
is an ending and worth nothing more.

`ValueIteration` goes through the states in the model's order, again and again. Each time, a
state becomes worth what its best action is worth by the values so far. It stops after a sweep
that changes no value by more than the tolerance.

`PolicyIteration` starts from a policy and works out what every state is worth under it, by
sweeps that stop the same way. Then, in each state, it switches to the best action by those
values, and works out the values again. It stops when no state has a better action.

Both return the table of what every action is worth by the values they ended with. As a policy
the table takes the action worth most, as the learners' tables do.

## Rules
- The defaults are a discount of 1, a tolerance of 1e-9 and at most 10,000 sweeps.
- Settings are checked when planning starts. The discount is from 0 to 1, the tolerance above 0
  and finite, and there is at least one sweep.
- A model lists every state the environment can be in, endings included, each once.
- A model is checked before planning. A state listed twice, a transition to a state not listed, a
  probability outside 0 to 1, or an action whose probabilities don't add up to 1 (within 1e-9) is
  refused as an invalid model. A reward that is NaN or infinite is refused too.
- Only the actions the environment lists for a state are asked about.
- A sweep goes through the states in the model's order and uses each new value as soon as it is
  worked out, so the same model gives the same table on every machine.
- If the cap on sweeps is reached first, planning fails with `NotConverged`. It never returns
  values that haven't settled. For policy iteration the cap counts the sweeps for every policy
  together.
- Policy iteration switches a state's action only to one worth more by more than the tolerance,
  so near-ties don't send it round in circles. Ties go to the action listed first.
- Policy iteration starts from a policy that ends every episode it can. The states that can end
  in one step take the first action that might end it. Then the states that might reach one of
  those take the first action that might, and so on outwards. A state that can't end takes its
  first action.
- `CliffWalking`, `WindyGridworld`, `FrozenLake`, `Taxi` and `RandomWalk` are models. Their
  transitions agree with their steps.
  - The two grids and `Taxi` have one transition for each action, of probability 1.
  - `FrozenLake` on slippery ice has three, a third each: where the move was aimed and a quarter
    turn to either side. Two can lead to the same cell, against an edge. On firm ice it has one.
  - `RandomWalk` has two, a half each: one state left and one right.
- Their states, in order: the grids' cells row by row from the top left, leaving out the cliff in
  `CliffWalking`, which can't be stood on. The random walk's from the left end, 0, to the right
  end. The taxi's 500 by row, column, passenger (red, green, yellow, blue, in the taxi) and
  destination.

## Not obvious
The best answers are known and the tests check them, with a discount of 1. Along the cliff the
start is worth -13 and through the wind -15, the shortest ways. The random walk's states are worth
1/6 to 5/6, as `RandomWalk::value` says. The taxi from yellow's cell with the passenger there and
bound for green is worth 11: a pick-up, eight moves and a drop-off cost 9, and the drop-off pays 20.
On firm ice with a discount of 0.9 the lake's start is worth 0.9^5, six steps from the goal.

On slippery ice the lake's start is worth 14/17, about 0.8235: the chance of reaching the goal
with no limit on steps, when every slip is taken into account. That is more than the 0.74 the
best way gets with Gymnasium's limit of 100 steps, because the safest way is slow. Both
planners get it to within 1e-7.

With a discount of 1, a state from which no way ends has no value: it costs more the longer it
goes on, and planning fails with `NotConverged`. With a discount below 1 it has one.

That is also why policy iteration doesn't start from the first action everywhere. On the cliff the
first action is up, which never ends, so its values would never settle. Starting from a policy
that ends means every policy after it ends too, where every step costs something.

A policy that never ends but costs nothing, such as aiming at a wall on the frozen lake, is worth
0 with a discount of 1. That is a real answer, and planning gives it.

`TicTacToe`, `Blackjack` and `TimeLimit` are not models. Tic-tac-toe's opponent could be written
down, but there are thousands of boards to list and its learners do well enough. Blackjack's
outcome when sticking hangs on the dealer's whole draw, which would have to be worked out card by
card. A time limit's count of steps isn't in the state, so what a step does can't be read from
the state alone.

`RandomWalk` already has a `states` method, which counts the states between the ends. The
model's list of states needs to be called as `Model::states(&walk)`.
