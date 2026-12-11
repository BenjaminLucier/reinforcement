---
code: [src/monte_carlo.rs, src/tabular.rs]
tests: [tests/monte_carlo.rs]
---
# Monte Carlo

Learning from whole episodes: on-policy Monte Carlo control, from Sutton and Barto, section 5.4.

## How it works
`MonteCarlo` acts as `Sarsa` does: it mostly takes the action it values most, and sometimes a
random one. It learns nothing while an episode runs. Once the episode is over, it works back from
the last step to the first, adding up the return: each step's reward plus the discount times the
return after it. It moves the value of each action it took towards the return that followed.

By default a value moves by one over the number of returns it has had, so it is the plain average
of them. It learns only from the first time an action was taken in a state in an episode, unless
told to learn from every time.

## Rules
- The settings, their checks and their defaults are those of `Sarsa`, but for the learning rate,
  which is by visits unless set. A number or any other schedule works too.
- First visits only, unless `with_every_visit(true)`. Every visit learns from the return after
  each time the action was taken in the state.
- Visits are counted per return learned from, so by visits, every visit averages all the returns
  seen, and first visit one return per episode.
- Within an episode the values are moved from the last step back to the first.
- A terminated episode's return is complete.
- A truncated episode is learned from as far as it went: its returns are short of what they would
  have been, by whatever would have come after the cut.
- An episode that never ends never returns. Wrap the environment in `TimeLimit`.
- The same settings and seed give the same table on every machine, if the environment repeats
  itself too.
- A state where the episode isn't over and no action is listed is refused, as is a reward that is
  NaN or infinite. The error comes at the step, before the episode is learned from.

## Not obvious
A truncated return can't be completed from the table, as `Sarsa` does with the value of the state
it stopped in, without it being a different method. So a time limit changes what is learned,
which it doesn't for the others. With a reward of 1 a step for ever and a discount of 0.5, a state
is worth 2. Cut off after five steps, first visit learns 1.9375 and every visit 1.6125, the
average of returns that shrink towards the cut.

Throwing truncated episodes away is worse. Early on, few episodes reach an end, so almost nothing
is learned, and the table's way goes round in loops. On the cliff with a limit of 100 it learned a
loop, where keeping them learned a way to the goal in 17 steps. On the taxi after 50,000 episodes
the mean return was -264 against -10.7.

Every visit does worse than first visit where an episode can come back to where it was. The later
times round a loop are followed by short returns, more so in an episode cut short, so going round
looks cheap. On the cliff it learns a loop. On the taxi after 50,000 episodes it gets -149 to first
visit's -10.7.

On the random walk both come within 0.02 of the true values with the defaults.

Blackjack is the book's own example for this method, and it suits it: hands are short, never
repeat a state, and the cards don't change. With 300,000 hands it learns play worth -0.051, against
-0.070 for the best fixed total to stick on and about -0.045 for `Sarsa`. With 500,000 hands it
gets -0.048.

Where episodes are long and the first ones wander, it is slow. On the cliff under a limit of 100,
the default settings learn a way of 17 steps that wanders, up to the top row and back down to the
edge; another seed learns a loop. `Sarsa` under the same limit also takes 17 steps, but along the
top row, as far from the edge as it can be. On the taxi under Gymnasium's limit of 200, it gets a
mean return of -82 after the default 10,000 episodes, with a third of the passengers not
delivered, and -10.7 after 50,000. `Sarsa` gets about 7.9 after 10,000 and delivers them all. An average of returns keeps the poor
returns of the early episodes, when the policy was worse, for as long as it learns. A constant
learning rate of 0.1 forgets them, and does a little better on the taxi, -67 after 10,000.
