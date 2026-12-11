//! Step-wise learning: an agent driven by its caller, and the loop `learn` runs.
//! Run with `cargo run --example step_wise`.

use reinforcement::environments::CliffWalking;
use reinforcement::{End, Environment, Learn, Policy, QLearning, ReinforcementError, Sarsa};

fn main() -> reinforcement::Result<()> {
    // ANCHOR: doors
    // Two doors: the left one pays 1 and the right one nothing. Each visit is one episode.
    let mut agent = Sarsa::new().with_learning_rate(0.5).agent()?;
    for _ in 0..50 {
        let door = agent.start("hall", &["left", "right"])?;
        agent.terminate(if door == "left" { 1.0 } else { 0.0 })?;
    }
    let best = agent.table().act(&"hall", &["left", "right"]);
    println!("after {} visits it goes {best:?}", agent.episodes());
    // ANCHOR_END: doors
    assert_eq!(best, Some(&"left"));

    // ANCHOR: loop
    // The loop `learn` runs, written out: the same table, bit for bit.
    let q_learning = QLearning::new().with_learning_rate(0.5).with_episodes(500);
    let mut cliff = CliffWalking::new();
    let mut agent = q_learning.agent()?;
    for _ in 0..500 {
        let state = cliff.reset();
        let mut action = agent.start(state, &cliff.actions(&state))?;
        loop {
            let step = cliff.step(&action);
            match step.end {
                Some(End::Terminated) => {
                    agent.terminate(step.reward)?;
                    break;
                }
                Some(End::Truncated) => {
                    agent.truncate(step.reward, &step.state, &cliff.actions(&step.state))?;
                    break;
                }
                None => {
                    action = agent.step(step.reward, step.state, &cliff.actions(&step.state))?;
                }
            }
        }
    }
    assert_eq!(
        agent.into_table(),
        q_learning.learn(&mut CliffWalking::new())?
    );
    // ANCHOR_END: loop

    // ANCHOR: refused
    let mut agent = Sarsa::new().agent()?;
    assert!(matches!(
        agent.step(0.0, 1, &[0]),
        Err(ReinforcementError::NoEpisode)
    ));
    agent.start(0, &[0])?;
    assert!(matches!(
        agent.start(0, &[0]),
        Err(ReinforcementError::EpisodeUnderway)
    ));
    assert!(matches!(
        agent.step(f64::NAN, 1, &[0]),
        Err(ReinforcementError::NonFiniteReward { .. })
    ));
    // A refused call changes nothing: the episode is still under way.
    assert!(agent.is_in_episode());
    // ANCHOR_END: refused
    Ok(())
}
