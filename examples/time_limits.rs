//! Time limits and recording: a cut-off that doesn't change what is learned, and a learning
//! curve. Run with `cargo run --example time_limits`.

use reinforcement::environments::{CliffWalking, Recorder, TimeLimit};
use reinforcement::{End, Environment, Learn, QLearning, Sarsa, Step, evaluate};

// ANCHOR: endless
/// One state and one action, worth 1 a step, for ever.
struct Endless;

impl Environment for Endless {
    type State = ();
    type Action = ();

    fn reset(&mut self) {}

    fn actions(&self, _state: &()) -> Vec<()> {
        vec![()]
    }

    fn step(&mut self, _action: &()) -> Step<()> {
        Step {
            state: (),
            reward: 1.0,
            end: None,
        }
    }
}
// ANCHOR_END: endless

fn main() -> reinforcement::Result<()> {
    // ANCHOR: time_limit
    // Cut every episode off after 5 steps, and count a reward one step later at half.
    let mut endless = TimeLimit::new(Endless, 5);
    let table = Sarsa::new().with_discount(0.5).learn(&mut endless)?;

    // 1 + 1/2 + 1/4 + ... = 2: what the state is worth with no limit.
    println!("{:.6}", table.value(&(), &()));
    // ANCHOR_END: time_limit
    assert!((table.value(&(), &()) - 2.0).abs() < 1e-9);

    // ANCHOR: truncated
    let mut short = TimeLimit::new(Endless, 2);
    short.reset();
    assert_eq!(short.step(&()).end, None);
    assert_eq!(short.step(&()).end, Some(End::Truncated));
    // ANCHOR_END: truncated

    // ANCHOR: recorder
    // The recorder goes outside the time limit, so that it sees the episodes cut short.
    let mut cliff = Recorder::new(TimeLimit::new(CliffWalking::new(), 1_000));
    Sarsa::new()
        .with_learning_rate(0.5)
        .with_episodes(500)
        .learn(&mut cliff)?;

    // The mean return of each 50 episodes in turn: a learning curve.
    let curve = cliff.window_means(50);
    println!("{curve:.1?}");
    // ANCHOR_END: recorder
    assert_eq!(cliff.episodes().len(), 500);
    assert_eq!(curve.len(), 10);
    // From about -107 at first to above -40 in every later window.
    assert!(curve[0] < -100.0);
    assert!(curve[1..].iter().all(|&mean| mean > -40.0));

    // ANCHOR: evaluate
    // The same recorder, cleared, watches the learned policy play.
    let mut cliff = Recorder::new(CliffWalking::new());
    let policy = QLearning::new()
        .with_learning_rate(0.5)
        .with_episodes(500)
        .learn(&mut cliff)?;
    cliff.clear();
    evaluate(&policy, &mut cliff, 3)?;
    assert_eq!(cliff.episodes().len(), 3);
    assert_eq!(cliff.episodes()[0].length, 13);
    assert_eq!(cliff.episodes()[0].end, Some(End::Terminated));
    // ANCHOR_END: evaluate
    Ok(())
}
