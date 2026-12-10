use std::fmt;

use crate::random::Random;
use crate::{End, Environment, Step};

/// The eight lines of three cells.
const LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

/// A player's mark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Mark {
    /// The agent, who moves first.
    X,
    /// The opponent.
    O,
}

/// A tic-tac-toe board: nine cells, numbered 0 to 8 from the top left, row by row.
///
/// It prints as three rows, with `.` for a free cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Board {
    cells: [Option<Mark>; 9],
}

impl Board {
    /// The mark in `cell`, or `None` if it is free or there is no such cell.
    pub fn mark(&self, cell: usize) -> Option<Mark> {
        self.cells.get(cell).copied().flatten()
    }

    /// The free cells, lowest first.
    pub fn free(&self) -> Vec<usize> {
        (0..9).filter(|&cell| self.cells[cell].is_none()).collect()
    }

    /// Who has three in a line, if anyone.
    pub fn winner(&self) -> Option<Mark> {
        LINES.iter().find_map(|&[a, b, c]| {
            self.cells[a]
                .filter(|_| self.cells[a] == self.cells[b] && self.cells[b] == self.cells[c])
        })
    }

    /// Whether the game is over: someone has won, or no cell is free.
    pub fn is_over(&self) -> bool {
        self.winner().is_some() || self.cells.iter().all(Option::is_some)
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, cell) in self.cells.iter().enumerate() {
            if index > 0 && index % 3 == 0 {
                writeln!(f)?;
            }
            f.write_str(match cell {
                Some(Mark::X) => "X",
                Some(Mark::O) => "O",
                None => ".",
            })?;
        }
        Ok(())
    }
}

/// Tic-tac-toe against an opponent who plays at random.
///
/// The agent plays X and moves first. The state is the [`Board`], and an action is the number of
/// a free cell. Each step is the agent's move and then the opponent's reply. A win is worth 1, a
/// loss -1, and a draw or any other move 0.
///
/// ```
/// use reinforcement::Environment;
/// use reinforcement::environments::{Mark, TicTacToe};
///
/// let mut game = TicTacToe::new();
/// let board = game.reset();
/// assert_eq!(game.actions(&board).len(), 9);
///
/// // The agent takes the centre, and the opponent replies somewhere.
/// let step = game.step(&4);
/// assert_eq!(step.state.mark(4), Some(Mark::X));
/// assert_eq!(step.state.free().len(), 7);
/// assert_eq!(step.end, None);
/// ```
#[derive(Debug, Clone)]
pub struct TicTacToe {
    board: Board,
    random: Random,
}

impl TicTacToe {
    /// A game with an empty board, and a seed of 0 for the opponent.
    pub fn new() -> Self {
        Self {
            board: Board::default(),
            random: Random::new(0),
        }
    }

    /// The seed of the opponent's moves. The same seed gives the same replies to the same
    /// moves, game after game from the first.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }

    fn over(&self, reward: f64) -> Step<Board> {
        Step {
            state: self.board,
            reward,
            end: Some(End::Terminated),
        }
    }
}

impl Default for TicTacToe {
    fn default() -> Self {
        Self::new()
    }
}

impl Environment for TicTacToe {
    type State = Board;
    type Action = usize;

    /// Clears the board. The opponent's random moves carry on from where they were, so the next
    /// game differs from the last.
    fn reset(&mut self) -> Board {
        self.board = Board::default();
        self.board
    }

    /// The free cells of `state`, lowest first, or none if the game is over there.
    fn actions(&self, state: &Board) -> Vec<usize> {
        if state.is_over() {
            Vec::new()
        } else {
            state.free()
        }
    }

    /// Marks the cell `action` for the agent, then a free cell at random for the opponent.
    ///
    /// # Panics
    ///
    /// If the game is over, or `action` isn't a free cell.
    fn step(&mut self, action: &usize) -> Step<Board> {
        assert!(
            !self.board.is_over(),
            "the game is over: call `reset` to start another"
        );
        assert!(
            *action < 9 && self.board.cells[*action].is_none(),
            "cell {action} isn't free:\n{}",
            self.board
        );
        self.board.cells[*action] = Some(Mark::X);
        if self.board.winner().is_some() {
            return self.over(1.0);
        }
        let free = self.board.free();
        if free.is_empty() {
            return self.over(0.0);
        }
        self.board.cells[free[self.random.below(free.len())]] = Some(Mark::O);
        if self.board.winner().is_some() {
            return self.over(-1.0);
        }
        Step {
            state: self.board,
            reward: 0.0,
            end: None,
        }
    }
}
