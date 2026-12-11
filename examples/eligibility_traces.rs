//! Eligibility traces: through the wind in 30 episodes, where one-step methods don't get there.
//! Run with `cargo run --example eligibility_traces`.

use reinforcement::environments::{CliffWalking, RandomWalk, TimeLimit, WindyGridworld};
use reinforcement::{Learn, QLambda, QLearning, Sarsa, SarsaLambda, evaluate};

fn main() -> reinforcement::Result<()> {
    // ANCHOR: windy
    // 30 episodes through the wind, each cut off after 1,000 steps.
    let mut windy = TimeLimit::new(WindyGridworld::new(), 1_000);
    let traced = SarsaLambda::new()
        .with_lambda(0.9)
        .with_learning_rate(0.5)
        .with_episodes(30);
    let one_step = Sarsa::new().with_learning_rate(0.5).with_episodes(30);

    let traced = evaluate(&traced.learn(&mut windy)?, &mut windy, 1)?;
    let one_step = evaluate(&one_step.learn(&mut windy)?, &mut windy, 1)?;
    println!("SarsaLambda: {traced}");
    println!("Sarsa:       {one_step}");
    // ANCHOR_END: windy
    // With traces it reaches the goal, in 19 steps; without, its way never gets there.
    assert_eq!(traced.truncated, 0);
    assert!(traced.mean_length < 25.0);
    assert_eq!(one_step.truncated, 1);

    // ANCHOR: accumulating
    // A lambda of 0.95 through the wind, on 10 seeds: how many learn a way to the goal?
    let mut reached = [0, 0];
    for (kind, accumulating) in [false, true].into_iter().enumerate() {
        for seed in 0..10 {
            let lambda = SarsaLambda::new()
                .with_lambda(0.95)
                .with_learning_rate(0.5)
                .with_accumulating_traces(accumulating)
                .with_episodes(30)
                .with_seed(seed);
            let policy = lambda.learn(&mut windy)?;
            if evaluate(&policy, &mut windy, 1)?.truncated == 0 {
                reached[kind] += 1;
            }
        }
    }
    println!(
        "replacing: {} of 10, accumulating: {} of 10",
        reached[0], reached[1]
    );
    // ANCHOR_END: accumulating
    assert_eq!(reached, [8, 0]);

    // ANCHOR: cliff
    // Near a costly edge, Q(lambda) keeps away from it where Q-learning doesn't.
    let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
    let q_lambda = QLambda::new()
        .with_learning_rate(0.5)
        .with_episodes(2_000)
        .learn(&mut cliff)?;
    let q_learning = QLearning::new()
        .with_learning_rate(0.5)
        .with_episodes(2_000)
        .learn(&mut cliff)?;
    let steps = |report: reinforcement::Evaluation| report.mean_length;
    println!(
        "Q(lambda) {} steps, Q-learning {} steps",
        steps(evaluate(&q_lambda, &mut cliff, 1)?),
        steps(evaluate(&q_learning, &mut cliff, 1)?)
    );
    // ANCHOR_END: cliff
    assert_eq!(evaluate(&q_lambda, &mut cliff, 1)?.mean_length, 17.0);
    assert_eq!(evaluate(&q_learning, &mut cliff, 1)?.mean_length, 13.0);

    // ANCHOR: lambda_zero
    // With a lambda of 0 they are the one-step methods, bit for bit.
    let walk = RandomWalk::new;
    assert_eq!(
        SarsaLambda::new().with_lambda(0.0).learn(&mut walk())?,
        Sarsa::new().learn(&mut walk())?
    );
    assert_eq!(
        QLambda::new().with_lambda(0.0).learn(&mut walk())?,
        QLearning::new().learn(&mut walk())?
    );
    // ANCHOR_END: lambda_zero
    Ok(())
}
