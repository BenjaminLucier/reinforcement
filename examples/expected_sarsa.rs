//! Expected Sarsa: Sarsa's safe way, without the luck of the next action.
//! Run with `cargo run --example expected_sarsa`.

use reinforcement::environments::{CliffWalking, TimeLimit};
use reinforcement::{ExpectedSarsa, Learn, QLearning, Sarsa, evaluate};

fn main() -> reinforcement::Result<()> {
    // ANCHOR: rates
    let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
    let mut ways = Vec::new();
    for rate in [0.1, 0.5, 1.0] {
        let expected = ExpectedSarsa::new()
            .with_learning_rate(rate)
            .learn(&mut cliff)?;
        let sarsa = Sarsa::new().with_learning_rate(rate).learn(&mut cliff)?;
        let expected_steps = evaluate(&expected, &mut cliff, 1)?.mean_length;
        let sarsa_steps = evaluate(&sarsa, &mut cliff, 1)?.mean_length;
        println!(
            "learning rate {rate}: Expected Sarsa {expected_steps}, Sarsa {sarsa_steps} steps"
        );
        ways.push((expected_steps, sarsa_steps));
    }
    // ANCHOR_END: rates
    // Expected Sarsa takes the same 15 steps at every rate. Sarsa goes by the top row, 17 steps,
    // and at a rate of 1 goes round in a loop until the limit of 100 stops it.
    assert_eq!(ways, [(15.0, 17.0), (15.0, 17.0), (15.0, 100.0)]);

    // ANCHOR: greedy
    // With no random moves to allow for, it learns what Q-learning learns, bit for bit.
    let expected = ExpectedSarsa::new().with_epsilon(0.0).with_episodes(200);
    let q_learning = QLearning::new().with_epsilon(0.0).with_episodes(200);
    let mut cliff = CliffWalking::new();
    assert_eq!(expected.learn(&mut cliff)?, q_learning.learn(&mut cliff)?);
    // ANCHOR_END: greedy
    Ok(())
}
