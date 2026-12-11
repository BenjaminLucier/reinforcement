//! Learning by acting: values on the random walk, the shared settings, and a schedule.
//! Run with `cargo run --example learning`.

use reinforcement::environments::{RandomWalk, TicTacToe};
use reinforcement::{Learn, Sarsa, Schedule, evaluate};

fn main() -> reinforcement::Result<()> {
    // ANCHOR: values
    // A walk with nothing to decide: there is one action, `()`, and the true values are known.
    let mut walk = RandomWalk::new();
    let table = Sarsa::new().with_learning_rate(0.02).learn(&mut walk)?;

    for state in 1..=5 {
        let learned = table.value(&state, &());
        println!(
            "state {state}: learned {learned:.3}, true {:.3}",
            walk.value(state)
        );
    }
    // ANCHOR_END: values
    for state in 1..=5 {
        assert!((table.value(&state, &()) - walk.value(state)).abs() < 0.05);
    }

    // ANCHOR: settings
    let sarsa = Sarsa::new()
        .with_learning_rate(0.1) // alpha: how far each update moves a value
        .with_discount(1.0) // gamma: what a reward one step later is worth
        .with_epsilon(0.1) // epsilon: how often to act at random
        .with_initial_value(0.0) // what an untried action is worth
        .with_episodes(10_000)
        .with_seed(0);
    assert_eq!(sarsa, Sarsa::new());
    // ANCHOR_END: settings

    // ANCHOR: schedule
    // Act at random half the time at first, and less and less over the first 10,000 games.
    let exploring = Schedule::Linear {
        from: 0.5,
        to: 0.01,
        episodes: 10_000,
    };
    let mut game = TicTacToe::new();
    let policy = Sarsa::new()
        .with_epsilon(exploring)
        .with_episodes(20_000)
        .learn(&mut game)?;
    let report = evaluate(&policy, &mut game, 1_000)?;
    println!("{report}");
    // ANCHOR_END: schedule
    // A win is worth 1, a draw 0 and a loss -1.
    assert!(report.mean_return > 0.8);

    // ANCHOR: invalid
    let refused = Sarsa::new().with_epsilon(1.5).learn(&mut RandomWalk::new());
    assert_eq!(
        refused.unwrap_err().to_string(),
        "invalid epsilon: must be from 0 to 1"
    );
    // ANCHOR_END: invalid
    Ok(())
}
