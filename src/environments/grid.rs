/// A square of a grid. Row 0 is the top row and column 0 the leftmost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Cell {
    /// The row, counted down from the top, from 0.
    pub row: usize,
    /// The column, counted from the left, from 0.
    pub column: usize,
}

impl Cell {
    /// The cell in `row` and `column`.
    pub const fn new(row: usize, column: usize) -> Self {
        Self { row, column }
    }

    /// The cell one step in `direction`, or this one if that would leave a grid of `rows` by
    /// `columns`.
    pub(crate) fn step(self, direction: Direction, rows: usize, columns: usize) -> Self {
        let Self { row, column } = self;
        match direction {
            Direction::Up => Self::new(row.saturating_sub(1), column),
            Direction::Down => Self::new((row + 1).min(rows - 1), column),
            Direction::Left => Self::new(row, column.saturating_sub(1)),
            Direction::Right => Self::new(row, (column + 1).min(columns - 1)),
        }
    }
}

/// A move of one square on a grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Direction {
    /// Towards row 0.
    Up,
    /// Towards the last column.
    Right,
    /// Towards the last row.
    Down,
    /// Towards column 0.
    Left,
}

impl Direction {
    /// The four directions: up, right, down, left.
    pub const ALL: [Self; 4] = [Self::Up, Self::Right, Self::Down, Self::Left];

    /// The direction a quarter turn to the left of this one.
    pub(crate) fn turned_left(self) -> Self {
        match self {
            Self::Up => Self::Left,
            Self::Left => Self::Down,
            Self::Down => Self::Right,
            Self::Right => Self::Up,
        }
    }

    /// The direction a quarter turn to the right of this one.
    pub(crate) fn turned_right(self) -> Self {
        match self {
            Self::Up => Self::Right,
            Self::Right => Self::Down,
            Self::Down => Self::Left,
            Self::Left => Self::Up,
        }
    }
}
