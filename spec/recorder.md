---
code: [src/environments/recorder.rs]
tests: [tests/recorder.rs]
---
# Recorder

Records each episode played through an environment, so learning can be watched.

## How it works
Learners run their own episodes, so there is nothing to call between them. `Recorder` wraps an
environment instead and passes everything through. As each episode is played it adds up the
rewards and counts the steps, and when the episode is over it keeps its return, its length and how
it ended.

`window_means` turns what was recorded into a learning curve: the mean return of the first n
episodes, of the next n, and so on.

## Rules
- The return is the rewards added up, with no discount.
- An episode is recorded on the step that ends it, with that end.
- A reset after steps that didn't end an episode records them as an episode with no end. A reset
  with no steps since the last one records nothing. Steps before the first reset are an episode
  too.
- The episode being played isn't among those recorded until it is over.
- `clear` forgets what was recorded. The episode being played carries on and is recorded when it is
  over.
- Steps taken on the wrapped environment directly are not recorded.
- `window_means(n)` leaves out the last episodes if there are fewer than n, so every mean is over n
  episodes. A window of 0 panics.
- Recording changes nothing: the same learner and seed learn the same table with or without it.
- A recorder of a model is a model with the same states and transitions. Planning plays no
  episodes, so it records none.

## Not obvious
Put the recorder outside a `TimeLimit` to record the episodes it cuts short as truncated. Inside it,
the recorder never sees the cut-off. It records such an episode only at the next reset, with no
end, and the last one not at all.

Unlike `TimeLimit`, a recorder can be a model, because nothing it keeps changes what a step does.

The same recorder can watch learning and then evaluation: learn through it, `clear` it, and
evaluate through it.

`Sarsa` with a learning rate of 0.5 on `CliffWalking`, in windows of 50 over 500 episodes, goes
from a mean return of -106.7 at first to between -20.5 and -36 after. Early on it wanders and falls
off the cliff. Later it walks the safe way, 17 steps, with a fall now and then from its random
moves.
