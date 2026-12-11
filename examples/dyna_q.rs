//! Dyna-Q: fewer steps of the environment, by replaying remembered ones, and where it fails.
//! Run with `cargo run --example dyna_q`.

use reinforcement::environments::{CliffWalking, FrozenLake, Recorder, TimeLimit};
use reinforcement::{DynaQ, Environment, Learn, Policy, QLearning, evaluate};

fn main() -> reinforcement::Result<()> {
    // ANCHOR: cliff
    // 30 episodes on the cliff, with 0, 5 and 50 planning updates after each real step.
    let mut results = Vec::new();
    for planning_steps in [0, 5, 50] {
        let mut cliff = Recorder::new(TimeLimit::new(CliffWalking::new(), 100));
        let dyna = DynaQ::new()
            .with_planning_steps(planning_steps)
            .with_learning_rate(0.5);
        let policy = dyna.with_episodes(30).learn(&mut cliff)?;

        let steps: usize = cliff.episodes().iter().map(|episode| episode.length).sum();
        let report = evaluate(&policy, &mut TimeLimit::new(CliffWalking::new(), 100), 1)?;
        println!(
            "{planning_steps:>2} planning steps: {steps} steps, then a return of {}",
            report.mean_return
        );
        results.push((steps, report.mean_return));
    }
    // ANCHOR_END: cliff
    // Without planning, which is Q-learning, the way learned doesn't reach the goal yet.
    assert_eq!(results[0].1, -100.0);
    // With planning it takes the 13-step way, after fewer steps of the environment.
    assert_eq!((results[1].1, results[2].1), (-13.0, -13.0));
    assert!(results[0].0 > results[1].0 && results[1].0 > results[2].0);

    // ANCHOR: slippery
    // On slippery ice an action can lead to three places, but Dyna-Q replays only the last.
    let lake = || TimeLimit::new(FrozenLake::new(), 100);
    let dyna = DynaQ::new().learn(&mut lake())?;
    let q_learning = QLearning::new().learn(&mut lake())?;

    let mut lake = lake();
    let start = lake.reset();
    let first = dyna.act(&start, &lake.actions(&start)).copied().unwrap();
    println!(
        "Dyna-Q values the start at {:.3}",
        dyna.value(&start, &first)
    );
    println!("Dyna-Q:     {}", evaluate(&dyna, &mut lake, 1_000)?);
    println!("Q-learning: {}", evaluate(&q_learning, &mut lake, 1_000)?);
    // ANCHOR_END: slippery
    // It values the start as if it could always get across, and never does.
    assert!(dyna.value(&start, &first) > 0.99);
    assert_eq!(evaluate(&dyna, &mut lake, 1_000)?.highest_return, 0.0);
    assert!(evaluate(&q_learning, &mut lake, 1_000)?.mean_return > 0.6);
    Ok(())
}
