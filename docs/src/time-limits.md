# Time limits and recording

Two wrappers change how episodes are played without changing the environment's rules.
`TimeLimit` cuts episodes short after a number of steps, so that an environment that could go on
for ever can be learned in. `Recorder` records each episode played through it, so that learning
can be watched as a learning curve. Both are environments themselves, so a learner or `evaluate`
takes them in place of the environment they wrap.

## Time limits

`TimeLimit::new(environment, limit)` ends every episode after at most `limit` steps. The step
that reaches the limit says the episode was `End::Truncated`, unless it ended of its own accord
on that very step:

```rust,ignore
{{#rustdoc_include ../../examples/time_limits.rs:truncated}}
```

Here is an environment that never ends: one state and one action, worth 1 a step, for ever.

```rust,ignore
{{#rustdoc_include ../../examples/time_limits.rs:endless}}
```

Cut off after five steps, with a discount of a half, Sarsa learns that the state is worth 2:

```rust,ignore
{{#rustdoc_include ../../examples/time_limits.rs:time_limit}}
```

### Why a cut-off isn't an ending

The **return** from step $t$ is the rewards after it, each one step later counted at $\gamma$
times the one before, where $\gamma$ is the discount:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}
$$

With a reward of 1 every step and $\gamma = 0.5$, that is a geometric series, and with no end to
the episode it adds up to

$$
G_t = \sum_{k=0}^{\infty} 0.5^k = \frac{1}{1 - 0.5} = 2.
$$

That is what the state is worth. A time limit doesn't change it: the world would have gone on.
So the learners treat the two endings differently on the last step. After a terminated step
nothing follows, and the step is worth its reward alone. After a truncated step the episode
could have gone on, so the step is worth its reward plus the value of the state it stopped in,
as any other step is. The value of that state stands in for the rewards the limit cut off, and
the learner still learns 2.

Taken as an ending, the cut-off would teach that the state is worth the five rewards seen,
$1 + 0.5 + 0.25 + 0.125 + 0.0625 = 1.9375$, or less from the later steps of each episode.
[Monte Carlo](monte-carlo.md) learns from returns alone, and learns exactly that.

### When a limit does change what is learned

A limit leaves values alone only if nothing depends on how many steps are left. If something
does, as when a bonus is paid for finishing within a deadline, the count of steps belongs in the
state, and running out is a terminated episode, an ending like any other. `TimeLimit` keeps its
count outside the state, which is also why it isn't a `Model`.

`TimeLimit::new` panics on a limit of 0, which leaves no room for a step. `into_inner` gives the
environment back.

## Recording

A learner runs its own episodes, so there is no gap between them to look at what happened.
`Recorder` wraps the environment instead. As each episode is played through it, it adds up the
rewards and counts the steps, and when the episode is over it keeps an `Episode`: its `total`
(the return, with no discount), its `length` in steps and its `end`.

```rust,ignore
{{#rustdoc_include ../../examples/time_limits.rs:recorder}}
```

`window_means(50)` is the mean return of the first 50 episodes, of the next 50, and so on: a
**learning curve**, smoothed by averaging. This prints

```text
[-106.7, -29.6, -28.8, -31.6, -35.9, -24.0, -20.5, -24.8, -24.7, -28.3]
```

In the first 50 episodes Sarsa wanders and falls off the cliff. After that it walks the safe way,
with a fall now and then from its random moves. The last episodes are left out of the curve if
there are fewer than the window's size, so every mean is over the same number. A window of 0
panics.

Wrappers nest, and the order matters:

```mermaid
flowchart LR
    learner["Sarsa::learn"] --> recorder["Recorder"]
    recorder --> limit["TimeLimit"] --> cliff["CliffWalking"]
```

Put the recorder outside the time limit, as here, so that it sees the step that truncates an
episode and records it with `End::Truncated`. Inside, it never sees the cut-off: it records the
episode only when the next reset starts another, with no end, and the last one not at all.

Recording changes nothing about the environment: a learner with the same seed learns the same
table through a recorder as without one. A recorder of a `Model` is a model too, with the same
rules, and planning records nothing since it plays no episodes.

### Learning, then evaluating

The same recorder can watch learning and then the learned policy. `clear` forgets what was
recorded, and [evaluating](evaluating.md) through the recorder records each episode played:

```rust,ignore
{{#rustdoc_include ../../examples/time_limits.rs:evaluate}}
```

`environment` and `environment_mut` reach the environment inside, and `into_inner` takes it out.
Steps taken on it directly aren't recorded.
