# Dyna-Q

Dyna-Q learns as Q-learning does from each step it takes, and also remembers what each step led
to. After every real step it replays a few remembered steps, drawn at random, and learns from
them as if they had happened again. Each step of the environment is so worth several
updates, and it learns in fewer episodes. Reach for it where steps of the environment are
expensive, such as a slow simulator or a real system, and where an action in a state always leads
to the same place.

On the cliff, 30 episodes of Q-learning aren't enough to find the goal; with planning they are,
after fewer steps:

```rust,ignore
{{#rustdoc_include ../../examples/dyna_q.rs:cliff}}
```

```text
 0 planning steps: 1970 steps, then a return of -100
 5 planning steps: 943 steps, then a return of -13
50 planning steps: 719 steps, then a return of -13
```

With no planning steps it is Q-learning, and its way still goes round until the limit of 100 cuts
it off. With 5 it takes the 13-step way after half the steps of the environment.

## How it works

Dyna-Q (Sutton and Barto, section 8.2) puts learning, a model and planning in one loop:

```mermaid
flowchart LR
    env["Environment"] -- "real step" --> direct["Q-learning update"]
    env -- "real step" --> memory["memory of steps"]
    memory -- "replayed step" --> planning["planning updates"]
    direct --> table["QTable"]
    planning --> table
    table -- "epsilon-greedy action" --> env
```

After each real step from $S_t$ with action $A_t$, reward $R_{t+1}$ and next state $S_{t+1}$:

1. **Learn**: Q-learning's update, from [Sarsa and Q-learning](sarsa-q-learning.md#q-learning).
2. **Remember**: for this state and action, the reward and where it led, replacing what was
   remembered before. This is the learned model: for each state and action taken, the last
   outcome.
3. **Plan**: a number of times, draw one of the remembered states and actions, each as likely as
   the others, and make the same update from its remembered reward and next state.

The planning updates are the same arithmetic as the real one, so each costs about as much, with no
step of the environment. With 0 planning steps it gives the same table as `QLearning`, bit for bit.

Replayed steps let a reward found at the goal spread back along the remembered way within one
episode, where Q-learning would pass it back one step per visit. That is why so few episodes are
enough. More planning steps help less and less for each one added: 5 halve the steps here, 50 do
only a little better.

Dyna-Q plans from a model it learns by acting, with no `Model` given. That is the difference from
[value iteration and policy iteration](planning.md), which plan from rules that are given and never
act.

## When it fails

It remembers only the last outcome of each action, and replays it as if it were certain. Where an
action can lead to more than one place, that is wrong, and can be badly wrong. On the slippery
frozen lake, where a move goes where it was aimed only one time in three:

```rust,ignore
{{#rustdoc_include ../../examples/dyna_q.rs:slippery}}
```

```text
Dyna-Q values the start at 1.000
Dyna-Q:     mean return 0.000 ± 0.000 over 1000 episodes, from 0.000 to 0.000, 100.0 steps on average, 1000 truncated
Q-learning: mean return 0.695 ± 0.015 over 1000 episodes, from 0.000 to 1.000, 39.3 steps on average, 55 truncated
```

Replayed steps that happened to slip the right way make every state look as good as the goal, and
its policy never reaches it. Use Q-learning, or [plan](planning.md) from the lake's rules, where
outcomes are left to chance. Where the environment changes over time, a remembered step is also
out of date until it is taken again.

## Options

| Setting | Default | Does |
|---|---|---|
| `with_planning_steps` | 5 | planning updates after each real step: any number, 0 for Q-learning |

The others are those of [Learning by acting](learning.md#settings). Planning takes no actions, so
epsilon doesn't apply to it; the seed also decides which remembered steps are replayed. By visits,
the learning rate counts planned updates too. See
[`DynaQ`](https://docs.rs/reinforcement/latest/reinforcement/struct.DynaQ.html).
