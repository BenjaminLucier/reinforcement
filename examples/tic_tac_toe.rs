//! Learns tic-tac-toe with SARSA, then plays one game and prints it.
//!
//! `cargo run --release --example tic_tac_toe`

use reinforcement::environments::TicTacToe;
use reinforcement::{Environment, Learn, Policy, Sarsa, evaluate};

fn main() -> reinforcement::Result<()> {
    let mut game = TicTacToe::new();
    let policy = Sarsa::new().with_episodes(50_000).learn(&mut game)?;
    println!("{} positions learned", policy.n_states());
    println!("{}\n", evaluate(&policy, &mut game, 10_000)?);

    let mut board = game.reset();
    loop {
        let actions = game.actions(&board);
        let Some(cell) = policy.act(&board, &actions) else {
            break;
        };
        let step = game.step(cell);
        println!("X takes cell {cell}:\n{}\n", step.state);
        if step.end.is_some() {
            println!(
                "{}",
                match step.reward {
                    reward if reward > 0.0 => "X wins.",
                    reward if reward < 0.0 => "O wins.",
                    _ => "A draw.",
                }
            );
            break;
        }
        board = step.state;
    }
    Ok(())
}
