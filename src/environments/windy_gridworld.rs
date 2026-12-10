use super::grid::{Cell, Direction};
use crate::{End, Environment, Model, Step, Transition};

/// How far up the wind blows in each column.
const WIND: [usize; 10] = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0];

/// Cross a grid to a goal, through a wind that blows the agent upwards on the way.
///
/// A grid of 7 rows and 10 columns. The agent starts at the left of the middle row, and the
/// goal is in the same row, seven columns on. In the middle columns a wind blows up the grid:
/// a move from one of them ends one or two cells higher than it otherwise would. Every step
/// costs 1, and the edges of the grid stop the agent.
///
/// The wind makes the straight line useless: the shortest way overshoots the goal and comes
/// back to it from the other side, in 15 steps.
///
/// ```
/// use reinforcement::environments::{Cell, Direction, WindyGridworld};
/// use reinforcement::Environment;
///
/// let mut grid = WindyGridworld::new();
/// assert_eq!(grid.reset(), Cell::new(3, 0));
///
/// // No wind in the first three columns.
/// for _ in 0..3 {
///     grid.step(&Direction::Right);
/// }
/// // A move from the fourth is blown one cell up.
/// assert_eq!(grid.step(&Direction::Right).state, Cell::new(2, 4));
/// ```
///
/// From Sutton and Barto, *Reinforcement Learning: An Introduction*, Example 6.5.
#[derive(Debug, Clone)]
pub struct WindyGridworld {
    position: Cell,
}

impl WindyGridworld {
    /// How many rows the grid has.
    pub const ROWS: usize = 7;
    /// How many columns the grid has.
    pub const COLUMNS: usize = 10;
    /// Where the agent starts: the left of the middle row.
    pub const START: Cell = Cell::new(3, 0);
    /// Where the episode ends.
    pub const GOAL: Cell = Cell::new(3, 7);

    /// The agent at the start.
    pub fn new() -> Self {
        Self {
            position: Self::START,
        }
    }

    /// How many cells up the wind blows a move made from `column`: 0 where there is no wind,
    /// or no such column.
    pub fn wind(column: usize) -> usize {
        WIND.get(column).copied().unwrap_or(0)
    }

    /// Where `action` from `cell` leads, wind and all.
    fn moved(cell: Cell, action: Direction) -> Cell {
        let Cell { row, column } = cell;
        // The move and the wind are added up before the edges stop anything, so a move down
        // against the bottom edge and a wind of one cancel out.
        let down = usize::from(action == Direction::Down);
        let up = usize::from(action == Direction::Up) + Self::wind(column);
        let row = (row + down).saturating_sub(up).min(Self::ROWS - 1);
        let column = match action {
            Direction::Left => column.saturating_sub(1),
            Direction::Right => (column + 1).min(Self::COLUMNS - 1),
            Direction::Up | Direction::Down => column,
        };
        Cell::new(row, column)
    }
}

impl Default for WindyGridworld {
    fn default() -> Self {
        Self::new()
    }
}

impl Environment for WindyGridworld {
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
        self.position = Self::moved(self.position, *action);
        Step {
            state: self.position,
            reward: -1.0,
            end: (self.position == Self::GOAL).then_some(End::Terminated),
        }
    }
}

impl Model for WindyGridworld {
    /// Every cell, row by row from the top left.
    fn states(&self) -> Vec<Cell> {
        (0..Self::ROWS)
            .flat_map(|row| (0..Self::COLUMNS).map(move |column| Cell::new(row, column)))
            .collect()
    }

    /// One transition: the moves and the wind are sure.
    fn transitions(&self, state: &Cell, action: &Direction) -> Vec<Transition<Cell>> {
        vec![Transition {
            probability: 1.0,
            state: Self::moved(*state, *action),
            reward: -1.0,
        }]
    }
}
