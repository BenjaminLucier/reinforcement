# reinforcement

Reinforcement learning for Rust.

[Book](https://benjaminlucier.github.io/reinforcement/) ·
[API docs](https://docs.rs/reinforcement) ·
[How it behaves](https://github.com/BenjaminLucier/reinforcement/tree/main/spec) ·
[Changelog](CHANGELOG.md)

> **Status:** early development, `0.0.x`. Every release may break the API.

This crate is for traditional reinforcement learning: the methods that learn by trying actions and
keeping count of how they turn out, with no neural networks. It is the sibling of
[predict](https://benjaminlucier.github.io/predict/), which does machine learning on feature
data, and [recommend](https://github.com/BenjaminLucier/recommend), which does recommender systems.

## What's here

- **`Environment`**, what an agent acts in: a state, the actions it allows, and a reward for each
  step. Write your own with three methods.
- **`TimeLimit`**: cuts the episodes of an environment short. A step says whether its episode
  ended or was cut short, so a time limit doesn't change what is learned.
- **`Recorder`**: records each episode played through an environment, its return, length and
  end, so learning can be watched as a learning curve.
- **`Sarsa`**: learns the value of every state and action by acting. For environments with few
  enough states to list. It allows for its own random moves, so it learns the safe way.
- **`QLearning`**: the same, but it learns the best way, however much it explores.
- **`ExpectedSarsa`**: learns the safe way as `Sarsa` does, with less noise, by averaging over
  what it could do next.
- **`NStepSarsa`**: learns as `Sarsa` does, from the next few rewards before the value of where
  it got to. A few steps often learn faster than one.
- **`SarsaLambda`** and **`QLambda`**: learn as `Sarsa` and `QLearning` do, and pass each
  update back to the actions taken before it in the episode, by their eligibility traces. A
  reward reaches the whole way that led to it in one episode.
- **`DoubleQLearning`**: learns as `QLearning` does, with two tables, each learning from the
  other's value of the action it values most. Where rewards are noisy, it doesn't overvalue the
  action that only looks best. It returns the mean of the two.
- **`DynaQ`**: learns as `QLearning` does, and also remembers where each action led and
  replays it, so it learns in fewer episodes. For environments where an action always leads to
  the same place.
- **`Agent`**: `Sarsa`, `QLearning`, `ExpectedSarsa`, `NStepSarsa`, `DynaQ`, `SarsaLambda`,
  `QLambda` or `DoubleQLearning` driven a step at a time, for when the caller owns the loop: a
  game engine, a simulator or a web service. Told each state and reward, asked for each action,
  with no environment.
- **`MonteCarlo`**: learns from whole episodes, moving each value towards the average of what
  followed. It learns nothing until an episode is over, so every episode must end.
- **`Schedule`**: lets epsilon and the learning rate change while learning, falling evenly or by
  a share each episode. An initial value above any return gets every action tried.
- **`Policy`**, what learning returns: it picks the action to take in a state. A `QTable` is one,
  and so is any rule of your own. A `QTable` can be saved and loaded again: see below.
- **`Model`**, an environment whose rules can be read: where each action can lead, how likely
  that is and what it is worth.
- **`ValueIteration`** and **`PolicyIteration`**: work out the best way to act from a model,
  without acting. They return a `QTable` too. `DynaQ` plans as well, but from what it has seen,
  with no model given.
- **`evaluate`**: how well a policy does over a number of episodes: the mean return with its
  standard error, the spread and range of the returns, and how long the episodes are. An episode
  is cut short at 10,000 steps, so a policy that loops can't make it hang; `Evaluator` sets
  another cap.
- **Bandits**, in `reinforcement::bandits`: which of a few arms to pull, learned one pull at a
  time. They are asked for an arm and told what it paid, so they fit a web request as well as a
  simulation. `EpsilonGreedy`, `Ucb1` and `ThompsonSampling`, and `BernoulliArms` to try them
  on.

Environments to try things on, in `reinforcement::environments`. All but `TicTacToe` and
`Blackjack` are models too:

- **`TicTacToe`**: against an opponent who plays at random.
- **`CliffWalking`**: a grid where the shortest way runs along a cliff's edge.
- **`WindyGridworld`**: a grid where a wind blows the agent off the straight line.
- **`RandomWalk`**: a walk with nothing to decide, where what each state is worth is known
  exactly.
- **`FrozenLake`**: a crossing between holes in the ice, where a step can slip sideways.
- **`Taxi`**: a passenger to pick up and set down where they want to go.
- **`Blackjack`**: a hand of cards against a dealer, decided by chance as much as by play.

The same settings and seed give the same result on every machine. The dependencies are
`thiserror` and `libm`, whose logarithm is the same on every machine.

**Features:** `serde` (off by default) makes a `QTable`, the environments' states and actions,
`Schedule`, `End`, `Evaluation` and `Episode` `Serialize` and `Deserialize`. It adds `serde` as a
dependency.

## Example

```rust
use reinforcement::environments::TicTacToe;
use reinforcement::{Environment, Learn, Policy, Sarsa, evaluate};

fn main() -> reinforcement::Result<()> {
    // The agent plays X. A win is worth 1, a draw 0 and a loss -1.
    let mut game = TicTacToe::new();
    let policy = Sarsa::new().with_episodes(50_000).learn(&mut game)?;

    // Prints "mean return 0.977 ± 0.002 over 10000 episodes, from -1.000 to 1.000,
    // 3.4 steps on average".
    println!("{}", evaluate(&policy, &mut game, 10_000)?);

    // Ask it for a move.
    let board = game.reset();
    let free = game.actions(&board);
    println!("it opens with cell {:?}", policy.act(&board, &free));
    Ok(())
}
```

[`examples/tic_tac_toe.rs`](examples/tic_tac_toe.rs) also plays a game and prints it:
`cargo run --release --example tic_tac_toe`.

A learner runs its own episodes. To watch it learn, learn through a `Recorder`:

```rust
use reinforcement::environments::{CliffWalking, Recorder};
use reinforcement::{Learn, Sarsa};

fn main() -> reinforcement::Result<()> {
    let mut cliff = Recorder::new(CliffWalking::new());
    Sarsa::new().with_learning_rate(0.5).with_episodes(500).learn(&mut cliff)?;

    // The mean return of every 50 episodes, from -106.7 at first to about -25 by the end.
    println!("{:?}", cliff.window_means(50));
    Ok(())
}
```

When something else owns the loop, drive a learner a step at a time:

```rust
use reinforcement::{Policy, Sarsa};

fn main() -> reinforcement::Result<()> {
    let mut agent = Sarsa::new().with_learning_rate(0.5).agent()?;

    // Each episode: start it, step for as long as it goes on, and end it.
    for _ in 0..100 {
        let mut action = agent.start(0, &["wait", "go"])?;
        action = agent.step(if action == "go" { 1.0 } else { 0.0 }, 1, &["wait", "go"])?;
        agent.terminate(if action == "go" { 1.0 } else { 0.0 })?;
    }

    // What it learned is a policy, to act on without exploring.
    println!("{:?}", agent.table().act(&0, &["wait", "go"]));
    Ok(())
}
```

## Saving a learned table

A `QTable` lists everything it holds with `entries`, in the order learning first gave each state
and action a value, and `QTable::from_entries` builds the same table again. That needs no
feature, so the table can be kept in any format:

```rust
use reinforcement::environments::CliffWalking;
use reinforcement::{Learn, QLearning, QTable};

fn main() -> reinforcement::Result<()> {
    let table = QLearning::new().with_episodes(500).learn(&mut CliffWalking::new())?;

    // One line per entry: row, column, direction and value.
    let lines: Vec<String> = table
        .entries()
        .map(|(cell, direction, value)| {
            format!("{} {} {direction:?} {value}", cell.row, cell.column)
        })
        .collect();

    // Built again from plain values, it is the same table.
    let entries = table.entries().map(|(cell, direction, value)| (*cell, *direction, value));
    let loaded = QTable::from_entries(table.initial_value(), entries)?;
    assert_eq!(loaded, table);
    println!("{} entries, the first: {}", lines.len(), lines[0]);
    Ok(())
}
```

With the `serde` feature, a table whose states and actions are serde types saves and loads as
one, in JSON or any other format serde has. For JSON, serde_json's `float_roundtrip` feature
loads every value exactly as it was saved:

```sh
cargo add reinforcement --features serde
cargo add serde_json --features float_roundtrip
```

```rust
use reinforcement::environments::{Taxi, TaxiAction, TaxiState};
use reinforcement::{Learn, QLearning, QTable};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let table = QLearning::new().with_episodes(2_000).learn(&mut Taxi::new())?;
    let json = serde_json::to_string(&table)?;

    // Loading checks every value, and refuses a state and action listed twice.
    let loaded: QTable<TaxiState, TaxiAction> = serde_json::from_str(&json)?;
    assert_eq!(loaded, table);
    Ok(())
}
```

The JSON is `{"initial_value":0.0,"entries":[{"state":...,"action":...,"value":...},...]}`.

## Out of scope

Deep reinforcement learning.

## Minimum Rust version

Rust 1.88.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this project by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions.
