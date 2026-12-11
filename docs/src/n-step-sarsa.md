# n-step Sarsa

n-step Sarsa learns as Sarsa does, but from the next $n$ rewards before the value of where it got
to, rather than from one. A reward then reaches the $n$ actions before it in a single update, and
each value leans less on values that are themselves still being learned. It sits between Sarsa,
at $n = 1$, and Monte Carlo, at $n$ as long as an episode. Reach for it where rewards come long
after the actions that earned them.

On Sutton and Barto's 19-state random walk (Example 7.1), a few steps learn the values faster
than one or many:

```rust,ignore
{{#rustdoc_include ../../examples/n_step_sarsa.rs:steps}}
```

```text
 1 steps: root mean square error 0.41
 2 steps: root mean square error 0.31
 4 steps: root mean square error 0.19
 8 steps: root mean square error 0.20
16 steps: root mean square error 0.31
```

After 10 walks, 4 steps are the closest to the true values.

## The n-step return

The **n-step return** from step $t$ is the next $n$ rewards, discounted, plus the discounted
value of the state and action $n$ steps on:

$$
G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{n-1} R_{t+n}
  + \gamma^n \, Q(S_{t+n}, A_{t+n})
$$

The value of $A_t$ in $S_t$ moves towards it:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ G_{t:t+n} - Q(S_t, A_t) \right]
$$

That update can only be made once the $n$ rewards are known, at step $t + n$. So the learner
keeps the last $n$ steps waiting, and each step updates the one $n$ steps before it. When the
episode terminates, nothing follows: each step still waiting learns, oldest first, from the
rewards after it alone. When it is truncated, each learns from the rewards up to the cut plus the
discounted value of the action chosen where it stopped, so a time limit changes nothing, as for
Sarsa.

With $n = 1$, $G_{t:t+1} = R_{t+1} + \gamma Q(S_{t+1}, A_{t+1})$ is Sarsa's target, and the
learner gives the same table as `Sarsa`, bit for bit:

```rust,ignore
{{#rustdoc_include ../../examples/n_step_sarsa.rs:one_step}}
```

With $n$ at least as long as any episode, no value is ever used and $G_{t:t+n}$ is the whole
return: every-visit [Monte Carlo](monte-carlo.md).

## Why a few steps do best

One step passes a reward back one state per visit: after a walk ends on the right, only the last
state has learned anything from it. $n$ steps pass it back $n$ states at once. But the more
rewards a target adds up, the more it carries the luck of a single walk: each step's random move
is in it. Too few steps learn slowly; too many follow the luck. Somewhere in between, here at 4,
does best. The best $n$ depends on the problem and on the learning rate.

## When it fails

With a fixed epsilon, a longer target carries the random moves of more steps after each action.
Where a random move is costly, as a pick-up in the wrong place costs 10 in `Taxi`, many steps make
the values noisy and slow to settle. It keeps only the last $n$ steps, so a long episode costs no
more memory than a short one, but each value is updated $n$ steps late, so with a large $n$ the
table lags behind what the agent has seen.

## Options

| Setting | Default | Does |
|---|---|---|
| `with_steps` | 4 | $n$, the rewards each value learns from: at least 1 |

The other settings are those of [Learning by acting](learning.md#settings). By visits, the
learning rate counts the updates of the action in the state. See
[`NStepSarsa`](https://docs.rs/reinforcement/latest/reinforcement/struct.NStepSarsa.html).
