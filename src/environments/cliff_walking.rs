use super::grid::{Cell, Direction};
use crate::{End, Environment, Model, Step, Transition};

/// Walk along the top of a cliff to the far end without falling off.
///
/// A grid of 4 rows and 12 columns. The agent starts in the bottom left corner and the goal is
/// the bottom right. The ten cells between them are the cliff. Every step costs 1. Stepping
/// off the cliff costs 100 and puts the agent back at the start, and the episode goes on. A
/// move into a wall leaves the agent where it is.
///
/// The shortest way runs along the cliff's edge, in 13 steps. Which way a method learns shows
/// what it learns from. [`QLearning`](crate::QLearning) takes the edge. [`Sarsa`](crate::Sarsa)
/// and [`ExpectedSarsa`](crate::ExpectedSarsa), which allow for their own random moves, keep a
/// row away from it, in 15 steps.
///
/// ```
/// use reinforcement::environments::{Cell, CliffWalking, Direction};
/// use reinforcement::Environment;
///
/// let mut cliff = CliffWalking::new();
/// assert_eq!(cliff.reset(), Cell::new(3, 0));
///
/// // Straight off the edge: back to the start, 100 worse off.
/// let step = cliff.step(&Direction::Right);
/// assert_eq!(step.state, Cell::new(3, 0));
/// assert_eq!(step.reward, -100.0);
/// assert_eq!(step.end, None);
/// ```
///
/// From Sutton and Barto, *Reinforcement Learning: An Introduction*, Example 6.6.
#[derive(Debug, Clone)]
pub struct CliffWalking {
    position: Cell,
}

impl CliffWalking {
    /// How many rows the grid has.
    pub const ROWS: usize = 4;
    /// How many columns the grid has.
    pub const COLUMNS: usize = 12;
    /// Where the agent starts: the bottom left corner.
    pub const START: Cell = Cell::new(3, 0);
    /// Where the episode ends: the bottom right corner.
    pub const GOAL: Cell = Cell::new(3, 11);

    /// The agent at the start.
    pub fn new() -> Self {
        Self {
            position: Self::START,
        }
    }

    /// Whether `cell` is part of the cliff: the bottom row between the start and the goal.
    pub fn is_cliff(cell: Cell) -> bool {
        cell.row == Self::START.row
            && cell.column > Self::START.column
            && cell.column < Self::GOAL.column
    }

    /// Where `action` from `cell` leads, and what it is worth.
    fn moved(cell: Cell, action: Direction) -> (Cell, f64) {
        let moved = cell.step(action, Self::ROWS, Self::COLUMNS);
        if Self::is_cliff(moved) {
            (Self::START, -100.0)
        } else {
            (moved, -1.0)
        }
    }
}

impl Default for CliffWalking {
    fn default() -> Self {
        Self::new()
    }
}

impl Environment for CliffWalking {
    type State = Cell;
    type Action = Direction;

    fn reset(&mut self) -> Cell {
        self.position = Self::START;
        self.position
    }

    /// The four directions, or none at the goal.
    fn actions(&self, state: &Cell) -> Vec<Direction> {
        if *state == Self::GOAL {
            Vec::new()
        } else {
            Direction::ALL.to_vec()
        }
    }

    fn step(&mut self, action: &Direction) -> Step<Cell> {
        let (state, reward) = Self::moved(self.position, *action);
        self.position = state;
        Step {
            state,
            reward,
            end: (state == Self::GOAL).then_some(End::Terminated),
        }
    }
}

impl Model for CliffWalking {
    /// Every cell but the cliff's, row by row from the top left.
    fn states(&self) -> Vec<Cell> {
        (0..Self::ROWS)
            .flat_map(|row| (0..Self::COLUMNS).map(move |column| Cell::new(row, column)))
            .filter(|&cell| !Self::is_cliff(cell))
            .collect()
    }

    /// One transition: the moves are sure.
    fn transitions(&self, state: &Cell, action: &Direction) -> Vec<Transition<Cell>> {
        let (state, reward) = Self::moved(*state, *action);
        vec![Transition {
            probability: 1.0,
            state,
            reward,
        }]
    }
}
