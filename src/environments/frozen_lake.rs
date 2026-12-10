use super::grid::{Cell, Direction};
use crate::random::Random;
use crate::{End, Environment, Model, ReinforcementError, Result, Step, Transition};

/// What a cell of a [`FrozenLake`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Tile {
    /// Ice that holds. The start is one of these.
    Frozen,
    /// A hole in the ice. Falling in ends the episode with nothing.
    Hole,
    /// Where the agent is going. Reaching it is worth 1.
    Goal,
}

/// Cross a frozen lake to a goal without falling through a hole, on ice too slippery to be sure
/// of a step.
///
/// The lake is a grid of ice with holes in it. The agent starts in one corner and the goal is
/// in the opposite one. Reaching the goal is worth 1 and ends the episode. Falling into a hole
/// ends it with nothing. No other step is worth anything.
///
/// The ice is slippery: a move goes where it was aimed one time in three, and to either side
/// the other two. So the way to cross is not the shortest one but the one where a slip can't
/// land in a hole. [`with_slippery(false)`](FrozenLake::with_slippery) turns that off.
///
/// ```
/// use reinforcement::environments::{Cell, FrozenLake, Tile};
/// use reinforcement::Environment;
///
/// let mut lake = FrozenLake::new();
/// assert_eq!(lake.reset(), Cell::new(0, 0));
/// assert_eq!(lake.tile(Cell::new(1, 1)), Some(Tile::Hole));
/// assert_eq!(lake.tile(Cell::new(3, 3)), Some(Tile::Goal));
/// ```
///
/// The two lakes are the ones [Gymnasium](https://gymnasium.farama.org) uses for its
/// `FrozenLake-v1`. It adds a limit of 100 steps to the small one and 200 to the large:
/// wrap this in a [`TimeLimit`](super::TimeLimit) for the same.
#[derive(Debug, Clone)]
pub struct FrozenLake {
    tiles: Vec<Tile>,
    columns: usize,
    start: Cell,
    slippery: bool,
    position: Cell,
    random: Random,
}

impl FrozenLake {
    /// The lake of 4 rows by 4 columns, slippery, with a seed of 0.
    pub fn new() -> Self {
        Self::known(&["SFFF", "FHFH", "FFFH", "HFFG"])
    }

    /// The lake of 8 rows by 8 columns, slippery, with a seed of 0.
    pub fn eight_by_eight() -> Self {
        Self::known(&[
            "SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF", "FFFHFFFF", "FHHFFFHF", "FHFFHFHF",
            "FFFHFFFG",
        ])
    }

    /// A lake of your own, a string for each row: `S` for the start, `F` for ice, `H` for a
    /// hole and `G` for a goal.
    ///
    /// ```
    /// use reinforcement::environments::FrozenLake;
    ///
    /// let lake = FrozenLake::from_rows(&["SFH", "FFG"])?;
    /// assert_eq!((lake.rows(), lake.columns()), (2, 3));
    /// # Ok::<(), reinforcement::ReinforcementError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// `InvalidParameter` if there are no rows, the rows differ in length, a letter is none of
    /// the four, there isn't exactly one start, or there is no goal.
    pub fn from_rows(rows: &[&str]) -> Result<Self> {
        let invalid = |reason| {
            Err(ReinforcementError::InvalidParameter {
                name: "rows",
                reason,
            })
        };
        let columns = rows.first().map_or(0, |row| row.len());
        if columns == 0 {
            return invalid("must have at least one row, and a cell in it");
        }
        let (mut tiles, mut start) = (Vec::new(), None);
        for (row, letters) in rows.iter().enumerate() {
            if letters.len() != columns {
                return invalid("must all be the same length");
            }
            for (column, letter) in letters.bytes().enumerate() {
                tiles.push(match letter {
                    b'S' if start.is_some() => return invalid("must have only one start"),
                    b'S' => {
                        start = Some(Cell::new(row, column));
                        Tile::Frozen
                    }
                    b'F' => Tile::Frozen,
                    b'H' => Tile::Hole,
                    b'G' => Tile::Goal,
                    _ => return invalid("must be made of the letters S, F, H and G"),
                });
            }
        }
        let Some(start) = start else {
            return invalid("must have a start");
        };
        if !tiles.contains(&Tile::Goal) {
            return invalid("must have a goal");
        }
        Ok(Self {
            tiles,
            columns,
            start,
            slippery: true,
            position: start,
            random: Random::new(0),
        })
    }

    /// One of the lakes built in, which are known to be well formed.
    fn known(rows: &[&str]) -> Self {
        match Self::from_rows(rows) {
            Ok(lake) => lake,
            Err(error) => unreachable!("a built-in lake is well formed: {error}"),
        }
    }

    /// Whether a move can slip sideways. It can unless told otherwise.
    #[must_use]
    pub fn with_slippery(mut self, slippery: bool) -> Self {
        self.slippery = slippery;
        self
    }

    /// The seed of the slips. The same seed gives the same slips for the same moves, episode
    /// after episode from the first.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }

    /// How many rows the lake has.
    pub fn rows(&self) -> usize {
        self.tiles.len() / self.columns
    }

    /// How many columns the lake has.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Where the agent starts.
    pub fn start(&self) -> Cell {
        self.start
    }

    /// What `cell` is, or `None` if it is off the lake.
    pub fn tile(&self, cell: Cell) -> Option<Tile> {
        if cell.column >= self.columns {
            return None;
        }
        self.tiles
            .get(cell.row * self.columns + cell.column)
            .copied()
    }
}

impl FrozenLake {
    /// Where a move in `direction` from `cell` ends, and what it is worth.
    fn slid(&self, cell: Cell, direction: Direction) -> (Cell, f64) {
        let state = cell.step(direction, self.rows(), self.columns);
        let reward = if self.tile(state) == Some(Tile::Goal) {
            1.0
        } else {
            0.0
        };
        (state, reward)
    }
}

impl Default for FrozenLake {
    fn default() -> Self {
        Self::new()
    }
}

impl Environment for FrozenLake {
    type State = Cell;
    type Action = Direction;

    fn reset(&mut self) -> Cell {
        self.position = self.start;
        self.position
    }

    /// The four directions, or none in a hole, on a goal or off the lake.
    fn actions(&self, state: &Cell) -> Vec<Direction> {
        if self.tile(*state) == Some(Tile::Frozen) {
            Direction::ALL.to_vec()
        } else {
            Vec::new()
        }
    }

    fn step(&mut self, action: &Direction) -> Step<Cell> {
        let direction = if self.slippery {
            match self.random.below(3) {
                0 => *action,
                1 => action.turned_left(),
                _ => action.turned_right(),
            }
        } else {
            *action
        };
        let (state, reward) = self.slid(self.position, direction);
        self.position = state;
        Step {
            state,
            reward,
            end: (self.tile(state) != Some(Tile::Frozen)).then_some(End::Terminated),
        }
    }
}

impl Model for FrozenLake {
    /// Every cell, row by row from the top left, holes and goals included.
    fn states(&self) -> Vec<Cell> {
        (0..self.rows())
            .flat_map(|row| (0..self.columns).map(move |column| Cell::new(row, column)))
            .collect()
    }

    /// On slippery ice three transitions, a third each: where the move was aimed, and a
    /// quarter turn to its left and to its right. They can lead to the same cell. On firm ice
    /// one.
    fn transitions(&self, state: &Cell, action: &Direction) -> Vec<Transition<Cell>> {
        let (directions, probability) = if self.slippery {
            let sides = vec![*action, action.turned_left(), action.turned_right()];
            (sides, 1.0 / 3.0)
        } else {
            (vec![*action], 1.0)
        };
        directions
            .into_iter()
            .map(|direction| {
                let (state, reward) = self.slid(*state, direction);
                Transition {
                    probability,
                    state,
                    reward,
                }
            })
            .collect()
    }
}
