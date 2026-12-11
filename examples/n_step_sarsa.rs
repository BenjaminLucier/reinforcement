//! n-step Sarsa on the 19-state random walk: a few steps learn faster than one or many.
//! Run with `cargo run --example n_step_sarsa`.

use reinforcement::environments::RandomWalk;
use reinforcement::{Learn, NStepSarsa, Sarsa};

fn main() -> reinforcement::Result<()> {
    // ANCHOR: steps
    // Sutton and Barto's Example 7.1: 19 states, the left end worth -1 and the right end 1.
    // After 10 walks, how far are the learned values from the true ones? Averaged over 100 runs.
    let mut errors = Vec::new();
    for steps in [1, 2, 4, 8, 16] {
        let mut total = 0.0;
        for run in 0..100 {
            let mut walk = RandomWalk::new()
                .with_states(19)
                .with_left_reward(-1.0)
                .with_seed(run);
            let n_step = NStepSarsa::new().with_steps(steps).with_learning_rate(0.2);
            let table = n_step.with_episodes(10).learn(&mut walk)?;
            let squares: f64 = (1..=19)
                .map(|state| (table.value(&state, &()) - walk.value(state)).powi(2))
                .sum();
            total += (squares / 19.0).sqrt();
        }
        println!(
            "{steps:>2} steps: root mean square error {:.2}",
            total / 100.0
        );
        errors.push(total / 100.0);
    }
    // ANCHOR_END: steps
    // 4 steps do best: 0.19, against 0.41 for 1 step and 0.31 for 16.
    let best = errors.iter().copied().fold(f64::INFINITY, f64::min);
    assert_eq!(best, errors[2]);
    assert!(errors[0] > 0.4 && errors[2] < 0.2 && errors[4] > 0.3);

    // ANCHOR: one_step
    // With 1 step it is Sarsa, bit for bit.
    let one = NStepSarsa::new()
        .with_steps(1)
        .learn(&mut RandomWalk::new())?;
    let sarsa = Sarsa::new().learn(&mut RandomWalk::new())?;
    assert_eq!(one, sarsa);
    // ANCHOR_END: one_step
    Ok(())
}
