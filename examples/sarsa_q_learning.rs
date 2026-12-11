//! Sarsa and Q-learning on the cliff: the safe way and the shortest way.
//! Run with `cargo run --example sarsa_q_learning`.

use reinforcement::environments::{Cell, CliffWalking, Direction, Recorder};
use reinforcement::{Environment, Learn, Policy, QLearning, QTable, Sarsa};

// ANCHOR: way
/// The cells the table's own way passes through, from the start, playing with no random moves.
fn way(table: &QTable<Cell, Direction>) -> Vec<Cell> {
    let mut cliff = CliffWalking::new();
    let mut cells = vec![cliff.reset()];
    while let Some(direction) = table.act(cells.last().unwrap(), &Direction::ALL) {
        let step = cliff.step(direction);
        cells.push(step.state);
        if step.end.is_some() || cells.len() > 100 {
            break;
        }
    }
    cells
}
// ANCHOR_END: way

fn main() -> reinforcement::Result<()> {
    // ANCHOR: learn
    // The defaults: 10,000 episodes, a learning rate of 0.1 and an epsilon of 0.1.
    let mut sarsa_cliff = Recorder::new(CliffWalking::new());
    let sarsa = Sarsa::new().learn(&mut sarsa_cliff)?;
    let mut q_cliff = Recorder::new(CliffWalking::new());
    let q_learning = QLearning::new().learn(&mut q_cliff)?;

    // The highest row each way reaches: row 3 is the cliff's, row 0 the top.
    let top = |cells: &[Cell]| cells.iter().map(|cell| cell.row).min();
    let (sarsa_way, q_way) = (way(&sarsa), way(&q_learning));
    println!(
        "Sarsa:      {} steps, up to row {:?}",
        sarsa_way.len() - 1,
        top(&sarsa_way)
    );
    println!(
        "Q-learning: {} steps, up to row {:?}",
        q_way.len() - 1,
        top(&q_way)
    );
    // ANCHOR_END: learn
    // Q-learning walks along the edge, in the row above the cliff, in 13 steps.
    assert_eq!(q_way.len() - 1, 13);
    assert_eq!(top(&q_way), Some(2));
    // Sarsa keeps a row further away, in 15.
    assert_eq!(sarsa_way.len() - 1, 15);
    assert_eq!(top(&sarsa_way), Some(1));

    // ANCHOR: online
    // The mean return of the last 1,000 episodes of learning, random moves and all.
    let last = |cliff: &Recorder<CliffWalking>| cliff.window_means(1_000)[9];
    println!(
        "while learning: Sarsa {:.1}, Q-learning {:.1}",
        last(&sarsa_cliff),
        last(&q_cliff)
    );
    // ANCHOR_END: online
    // Q-learning's random moves throw it off the edge now and then: it does worse while learning.
    assert!(last(&sarsa_cliff) > -25.0);
    assert!(last(&q_cliff) < -40.0);

    // ANCHOR: values
    // What each values the first move, up from the start.
    let up = Direction::Up;
    let start = CliffWalking::START;
    println!(
        "Sarsa {:.1}, Q-learning {:.1}",
        sarsa.value(&start, &up),
        q_learning.value(&start, &up)
    );
    // ANCHOR_END: values
    // Q-learning's value is that of the shortest way, 13 steps.
    assert!((q_learning.value(&start, &up) + 13.0).abs() < 0.01);
    assert!(sarsa.value(&start, &up) < -15.0);
    Ok(())
}
