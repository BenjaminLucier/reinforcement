---
code: [src/sarsa_lambda.rs, src/q_lambda.rs, src/traces.rs, src/agent.rs, src/tabular.rs]
tests: [tests/eligibility_traces.rs]
---
# Eligibility traces

Passing each step's update back to the actions taken before it in the episode: tabular
SARSA(λ) and Watkins's Q(λ) with the backward view's traces, from Sutton and Barto, 1st edition
sections 7.5 and 7.6, 2nd edition chapter 12.

## How it works
`SarsaLambda` acts as `Sarsa` does and `QLambda` as `QLearning` does. Each also keeps a trace for
every action it has taken in a state this episode: a number that says how much of the next update
that value gets.

After each step it works out the error: the reward, plus the discounted value of the next action
for `SarsaLambda` or of the best action in the next state for `QLambda`, less the value of the
action just taken. It sets the trace of the action just taken to 1, or adds 1 to it with
accumulating traces. Then it moves every traced value by the learning rate times the error times
its trace. Then every trace is multiplied by the discount times lambda, so the actions further
back get less of each later update.

`QLambda` cuts its traces after an exploring action. Once it has chosen the next action, if that
action is valued below the best in its state, every trace goes to 0 instead of fading. What
follows a random action says nothing about acting at the best, which is what Q-learning learns.

Traces are of one episode. The end of an episode, by `terminate` or `truncate`, drops them.

`agent` returns an `Agent` the caller drives a step at a time: see
[Step-wise learning](step-wise.md). `learn` is that agent driven through the environment, so the
two give the same table for the same settings, seed and steps.

## Rules
- The settings, their checks and their defaults are those of `Sarsa`, plus lambda, 0.9 unless set,
  and whether traces accumulate, no unless set. Lambda is checked when learning starts, after the
  other settings, and must be from 0 to 1: anything else, NaN included, is refused as an invalid
  `lambda`.
- With a lambda of 0, `SarsaLambda` gives the same table and actions as `Sarsa`, and `QLambda` as
  `QLearning`, bit for bit, for the same settings and seed, with either kind of trace, through
  `learn` and step-wise, cut short or not.
- `SarsaLambda` chooses the next action before the update, as `Sarsa` does. `QLambda` chooses it
  after, as `QLearning` does, and then decides whether to cut.
- An action counts as one of the best, for the cut, if its value is not below the highest in its
  state, read after the update. A random action that happens to be one of the best doesn't cut.
- Replacing traces, the default, set the trace of the action just taken to 1. Accumulating ones
  add 1 to it. They differ only when an episode takes the same action in the same state again
  before its trace has faded.
- A terminated episode: the last error is the reward alone. A truncated one: the reward plus the
  discounted value of the next action, chosen in the state it stopped in but not taken, for
  `SarsaLambda`, or of the best action there for `QLambda`, as for `Sarsa` and `QLearning`.
- The learning rate, by visits, counts the action just taken in its state, once a step. Every
  traced value moves at 1 over its own count. Otherwise every traced value moves at the episode's
  rate.
- A trace that falls below 10^-6 after fading is dropped, and with it that value's share of later
  updates in the episode.
- The same settings and seed give the same table on every machine, if the environment repeats
  itself too. Traces are kept in the order first taken, not in a hash map's order.
- Driven by hand, `into_table` drops the traces with the last action. A refused call changes no
  trace.

## Not obvious
With a lambda of 0 the trace of the action just taken is 1 and every other is 0 and dropped. The
update is then the learning rate times the error times 1, and the error is what was seen less the
value, so it is the one-step update, `value + rate * (seen - value)`, to the last bit.
Multiplying by 1 is exact in floating point.

Each traced value moves by its own rate, the shared error and its own trace, and reads nothing
another update writes, so the order of the updates changes nothing. The traces are still kept in
a list, in the order first taken, so that dropping faded ones and anything added later can't
depend on a hash map.

Dropping traces below 10^-6 keeps a step's cost to the actions taken in roughly the last
`ln(10^-6) / ln(discount × lambda)` steps: 131 at a product of 0.9, 1,375 at 0.99. What a dropped
trace would still have moved a value is at most 10^-6 of one update. A trace that never fades,
with a discount and lambda of 1, is never dropped, and every step of an episode then updates every
action taken before it.

By visits, each traced value moves at 1 over its own count, not the count of the action just
taken. A value updated through its trace many times is still moved as one learned from that many
visits, and a lambda of 0 is still one-step SARSA by visits. The book doesn't cover a rate that
changes by visits.

The book's replacing traces in the 1st edition also set the traces of the other actions in the
same state to 0. Here they don't: the other actions keep their traces, as in the 2nd edition.

Accumulating traces can grow past 1 when an episode loops, and then move a value further than the
error. Through the wind with a learning rate of a half, a lambda of 0.95 and accumulating traces,
`SarsaLambda` comes apart: over 30 episodes on seeds 0 to 9, learning takes 24,828 steps on
average, some seeds reaching the limit of 1,000 in every episode, and no learned policy reaches the
goal. Replacing traces with the same settings take 2,513 steps on average, and 8 of the 10
policies reach the goal.

A reward reaches the actions that led to it in the same episode, not one step back per episode.
On the 19-state random walk with a left end worth -1, after 10 episodes with a learning rate of
0.2, the root mean square error against the true values, averaged over 100 walks, is 0.41 with a
lambda of 0, 0.35 with 0.4, 0.24 with 0.8, 0.21 with 0.9 and 0.29 with 1.

Through the wind under a limit of 1,000, with a learning rate of a half, after 30 episodes on
seeds 0 to 9, a lambda of 0 never learns the way to the goal, after 3,441 to 3,926 steps for
`Sarsa` and 3,244 to 3,453 for `QLearning`. With 0.9, `SarsaLambda` learns a way to it on every
seed, after 2,135 to 2,746 steps, and `QLambda` on 9 of 10, after 1,941 to 3,092.

The default lambda of 0.9 is where the wind and the walk do well here and near the book's own
choices. Nearer 1 the values follow the luck of each episode more, and accumulating traces come
apart.

On the cliff, with a learning rate of a half, after 2,000 episodes, `QLearning` values the start
at -13, the way along the edge, and `QLambda` at -17, the way along the top row. The likely cause:
early on, while untried moves into the cliff still look best, a fall's -100 is passed back by the
traces to the moves before it, and the states near the edge, seldom met once it keeps away, are
seldom put right. Through the wind, where nothing is that costly, it learns the values value
iteration works out: -15 from the start, to within 10^-9, after 2,000 episodes.

Watkins's cut makes `QLambda` learn less from each episode the more it explores: every random
action that isn't one of the best ends the traces before it. Peng's Q(λ) and true online TD(λ),
which don't cut, are not here.
