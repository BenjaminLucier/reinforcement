//! Environments to try algorithms on.

mod cliff_walking;
mod grid;
mod random_walk;
mod tic_tac_toe;
mod time_limit;
mod windy_gridworld;

pub use cliff_walking::CliffWalking;
pub use grid::{Cell, Direction};
pub use random_walk::RandomWalk;
pub use tic_tac_toe::{Board, Mark, TicTacToe};
pub use time_limit::TimeLimit;
pub use windy_gridworld::WindyGridworld;
