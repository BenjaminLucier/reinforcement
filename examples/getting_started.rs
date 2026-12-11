//! Getting started: Q-learning finds the shortest way along the cliff.
//! Run with `cargo run --example getting_started`.

// ANCHOR: all
use reinforcement::environments::{CliffWalking, Direction};
use reinforcement::{Environment, Learn, Policy, QLearning, evaluate};

fn main() -> reinforcement::Result<()> {
    // A grid of 4 by 12, where the shortest way to the goal runs along a cliff's edge.
    let mut cliff = CliffWalking::new();

    // Learn for 500 episodes, moving each value half way towards what was just seen.
    let policy = QLearning::new()
        .with_learning_rate(0.5)
        .with_episodes(500)
        .learn(&mut cliff)?;

    // Play the learned policy once, with no random moves, and report how it did.
    let report = evaluate(&policy, &mut cliff, 1)?;
    println!("{report}");

    // Ask it for the first move.
    let start = cliff.reset();
    let first = policy.act(&start, &Direction::ALL);
    println!("from {start:?} it goes {first:?}");
    // ANCHOR_END: all

    // Every step costs 1, and the shortest way is 13 steps.
    assert_eq!(report.mean_return, -13.0);
    assert_eq!(report.mean_length, 13.0);
    assert_eq!(first, Some(&Direction::Up));
    assert_eq!(
        report.to_string(),
        "mean return -13.000 ± 0.000 over 1 episode, from -13.000 to -13.000, 13.0 steps on \
         average"
    );
    Ok(())
}
