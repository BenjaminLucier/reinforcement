//! Environments to try algorithms on.

mod blackjack;
mod cliff_walking;
mod frozen_lake;
mod grid;
mod random_walk;
mod recorder;
mod taxi;
mod tic_tac_toe;
mod time_limit;
mod windy_gridworld;

pub use blackjack::{Blackjack, Hand, Play};
pub use cliff_walking::CliffWalking;
pub use frozen_lake::{FrozenLake, Tile};
pub use grid::{Cell, Direction};
pub use random_walk::RandomWalk;
pub use recorder::{Episode, Recorder};
pub use taxi::{Landmark, Passenger, Taxi, TaxiAction, TaxiState};
pub use tic_tac_toe::{Board, Mark, TicTacToe};
pub use time_limit::TimeLimit;
pub use windy_gridworld::WindyGridworld;
