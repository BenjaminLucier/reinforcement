---
code: [src/dyna_q.rs, src/agent.rs, src/tabular.rs]
tests: [tests/dyna_q.rs]
---
# Dyna-Q

Learning from each step and from steps remembered: tabular Dyna-Q, from Sutton and Barto,
section 8.2.

## How it works
`DynaQ` acts and learns from each step as `QLearning` does. After each real step's update it
remembers, for the action in the state it was taken in, the reward and where it led: the next
state and the actions that can be taken there, or that the episode ended. What it remembered for
that action before is replaced. Then it makes a number of planning updates. Each draws one of the
state and action pairs it remembers, every one as likely as the others, and moves its value as
Q-learning would if the step had just happened again as it did last time. Then it chooses the next
action.

What it remembers is a model of the environment, learned by acting. It needs no `Model`, and works
with any environment. `ValueIteration` and `PolicyIteration` are the other way round: they plan from
a `Model` they are given, every state and transition with its probability, and never act.

`agent` returns an `Agent` the caller drives a step at a time: see
[Step-wise learning](step-wise.md). `learn` is that agent driven through the environment, so the two
give the same table for the same settings, seed and steps.

## Rules
- The settings, their checks and their defaults are those of `QLearning`, plus the number of
  planning steps: 5 unless set. Any number is allowed, 0 included.
- With 0 planning steps it gives the same table as `QLearning`, bit for bit, for the same settings
  and seed. Planning draws random numbers only when there are planning steps.
- The order after each real step: the Q-learning update, then remembering it, then the planning
  updates, then choosing the next action.
- A step that terminated the episode is remembered as ending it: replayed, it learns from its reward
  alone.
- A step that was cut short is remembered as leading to the state it stopped in, with the actions
  there, and replayed like any other step: from its reward plus the best value there. That is how
  Q-learning learns from it when it happens, and what lets a time limit leave the values alone. The
  book has no cut-offs.
- Planning follows the step that ends an episode too, `terminate` or `truncate`.
- A replayed step learns from the best value in the next state among the actions remembered there,
  as they stand at that update.
- Which pair is replayed is drawn with the crate's own random numbers, from the pairs in the order
  they were first met. It doesn't depend on how a hash map orders its keys, so the same settings and
  seed give the same table on every machine and every run.
- Planning updates use the learning rate as real ones do. By visits, they count as visits.
- Epsilon is only for choosing real actions. Planning takes none.
- A refused call to the agent remembers nothing and makes no planning update.
- The memory holds one entry for each state and action taken, so it grows with the table, not with
  the number of steps.

## Not obvious
Planning makes each real step worth more updates, so it takes fewer episodes and fewer steps of the
environment. It costs about one update per planning step, with no step of the environment. On the
cliff under a limit of 100, with a learning rate of a half, after 30 episodes on seeds 0 to 4,
Q-learning's policy never reaches the goal and learning took 1,847 to 2,040 steps. With 5 planning
steps the policy takes the 13-step way on every seed, after 912 to 958 steps, and with 50 after 682
to 787. Through the wind after 50 episodes, Q-learning still doesn't reach the goal after 3,500 to
3,641 steps, and 5 planning steps take the 15-step way after 2,148 to 2,206. After 200 episodes on
the cliff with 5 planning steps, the values along the learned way are those value iteration works
out, -13 from the start.

The default of 5 is the middle of the book's maze figure (0, 5 and 50). It already halves the
steps on the cliff, for six updates per step instead of one. More planning steps help less and less
for each one added, and each costs as much as an update.

The book's Dyna-Q assumes that an action in a state always leads to the same place. It remembers
only the last outcome, and replays it as if it were certain. Where an action can lead to more than
one place, that is wrong, and can be badly wrong. On the slippery frozen lake under a limit of
100, after 10,000 episodes, Q-learning's policy reaches the goal 71% of the time, against about
74% at best. Dyna-Q with 5 planning steps values the start at more than 0.99, as if it could always
get across, and its policy never reaches the goal: replayed steps that happened to slip the right
way make every state look as good as the goal. A model that counts each outcome would fix it, but is
not this method.

Dyna-Q+ and prioritized sweeping, the book's later variations, are not here.
