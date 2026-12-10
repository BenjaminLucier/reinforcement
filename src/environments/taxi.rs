use super::grid::{Cell, Direction};
use crate::random::Random;
use crate::{End, Environment, Model, Step, Transition};

/// One of the four places in a [`Taxi`] grid where a passenger waits or wants to go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Landmark {
    /// The top left corner.
    Red,
    /// The top right corner.
    Green,
    /// The bottom left corner.
    Yellow,
    /// The bottom row, fourth column.
    Blue,
}

impl Landmark {
    /// The four landmarks: red, green, yellow, blue.
    pub const ALL: [Self; 4] = [Self::Red, Self::Green, Self::Yellow, Self::Blue];

    /// The cell the landmark is in.
    pub const fn cell(self) -> Cell {
        match self {
            Self::Red => Cell::new(0, 0),
            Self::Green => Cell::new(0, 4),
            Self::Yellow => Cell::new(4, 0),
            Self::Blue => Cell::new(4, 3),
        }
    }
}

/// Where a [`Taxi`]'s passenger is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Passenger {
    /// Waiting at a landmark, or set down there.
    At(Landmark),
    /// Riding in the taxi.
    InTaxi,
}

/// Everything about a [`Taxi`] episode at one moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TaxiState {
    /// The cell the taxi is in.
    pub taxi: Cell,
    /// Where the passenger is.
    pub passenger: Passenger,
    /// Where the passenger wants to go.
    pub destination: Landmark,
}

impl TaxiState {
    /// Whether the passenger has been set down where they wanted to go.
    pub fn is_delivered(&self) -> bool {
        self.passenger == Passenger::At(self.destination)
    }
}

/// What a [`Taxi`] can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TaxiAction {
    /// Drive one cell.
    Move(Direction),
    /// Take the passenger on board.
    PickUp,
    /// Set the passenger down.
    DropOff,
}

impl TaxiAction {
    /// The six actions: the four moves, picking up and dropping off.
    pub const ALL: [Self; 6] = [
        Self::Move(Direction::Up),
        Self::Move(Direction::Right),
        Self::Move(Direction::Down),
        Self::Move(Direction::Left),
        Self::PickUp,
        Self::DropOff,
    ];
}

/// Drive a taxi to a passenger, pick them up, and set them down where they want to go.
///
/// A grid of 5 rows and 5 columns with a few walls in it and four landmarks. Each episode
/// starts with the taxi in a random cell, the passenger at a random landmark and wanting to go
/// to a different one. Every step costs 1. Setting the passenger down at their destination is
/// worth 20 and ends the episode. Trying to pick up where there is no passenger, or to drop
/// off away from a landmark or with nobody on board, costs 10.
///
/// It has 500 states, which makes it a larger test of a tabular method than a single grid:
/// the same cell means something different with the passenger waiting, on board, or bound for
/// another landmark.
///
/// ```
/// use reinforcement::environments::{Passenger, Taxi};
/// use reinforcement::Environment;
///
/// let mut taxi = Taxi::new();
/// let state = taxi.reset();
/// assert_ne!(state.passenger, Passenger::At(state.destination));
/// assert_eq!(taxi.actions(&state).len(), 6);
/// ```
///
/// From Dietterich, *Hierarchical Reinforcement Learning with the MAXQ Value Function
/// Decomposition* (2000), with the rewards and layout of
/// [Gymnasium](https://gymnasium.farama.org)'s `Taxi-v3`, which also cuts an episode off after
/// 200 steps: wrap this in a [`TimeLimit`](super::TimeLimit) for the same.
#[derive(Debug, Clone)]
pub struct Taxi {
    state: TaxiState,
    start: Option<TaxiState>,
    random: Random,
}

impl Taxi {
    /// How many rows and columns the grid has.
    pub const SIZE: usize = 5;

    /// A taxi with a seed of 0.
    pub fn new() -> Self {
        Self {
            state: TaxiState {
                taxi: Cell::new(0, 0),
                passenger: Passenger::At(Landmark::Yellow),
                destination: Landmark::Green,
            },
            start: None,
            random: Random::new(0),
        }
    }

    /// The seed of where each episode starts. The same seed gives the same starts, one after
    /// another from the first.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }

    /// Starts every episode from `start`, not from a random state.
    #[must_use]
    pub fn with_start(mut self, start: TaxiState) -> Self {
        self.start = Some(start);
        self
    }

    /// Whether a wall stands between `cell` and the cell to its right.
    pub fn is_walled(cell: Cell) -> bool {
        matches!((cell.row, cell.column), (0 | 1, 1) | (3 | 4, 0 | 2))
    }

    /// Where a move from `cell` ends: one cell on, or `cell` itself against a wall or an edge.
    fn moved(cell: Cell, direction: Direction) -> Cell {
        let blocked = match direction {
            Direction::Right => Self::is_walled(cell),
            Direction::Left => {
                cell.column > 0 && Self::is_walled(Cell::new(cell.row, cell.column - 1))
            }
            Direction::Up | Direction::Down => false,
        };
        if blocked {
            cell
        } else {
            cell.step(direction, Self::SIZE, Self::SIZE)
        }
    }
}

impl Taxi {
    /// Where `action` in `state` leads, and what it is worth.
    fn outcome(state: TaxiState, action: TaxiAction) -> (TaxiState, f64) {
        let TaxiState {
            taxi,
            passenger,
            destination,
        } = state;
        let mut next = state;
        let here = Landmark::ALL
            .into_iter()
            .find(|landmark| landmark.cell() == taxi);
        let reward = match (action, passenger, here) {
            (TaxiAction::Move(direction), _, _) => {
                next.taxi = Self::moved(taxi, direction);
                -1.0
            }
            (TaxiAction::PickUp, Passenger::At(landmark), Some(here)) if landmark == here => {
                next.passenger = Passenger::InTaxi;
                -1.0
            }
            (TaxiAction::DropOff, Passenger::InTaxi, Some(here)) => {
                next.passenger = Passenger::At(here);
                if here == destination { 20.0 } else { -1.0 }
            }
            (TaxiAction::PickUp | TaxiAction::DropOff, _, _) => -10.0,
        };
        (next, reward)
    }
}

impl Default for Taxi {
    fn default() -> Self {
        Self::new()
    }
}

impl Environment for Taxi {
    type State = TaxiState;
    type Action = TaxiAction;

    fn reset(&mut self) -> TaxiState {
        self.state = self.start.unwrap_or_else(|| {
            let cell = self.random.below(Self::SIZE * Self::SIZE);
            let passenger = self.random.below(4);
            // One of the three other landmarks.
            let destination = (passenger + 1 + self.random.below(3)) % 4;
            TaxiState {
                taxi: Cell::new(cell / Self::SIZE, cell % Self::SIZE),
                passenger: Passenger::At(Landmark::ALL[passenger]),
                destination: Landmark::ALL[destination],
            }
        });
        self.state
    }

    /// The six actions, or none once the passenger is delivered.
    fn actions(&self, state: &TaxiState) -> Vec<TaxiAction> {
        if state.is_delivered() {
            Vec::new()
        } else {
            TaxiAction::ALL.to_vec()
        }
    }

    fn step(&mut self, action: &TaxiAction) -> Step<TaxiState> {
        let (state, reward) = Self::outcome(self.state, *action);
        self.state = state;
        Step {
            state,
            reward,
            end: state.is_delivered().then_some(End::Terminated),
        }
    }
}

impl Model for Taxi {
    /// All 500: by the taxi's row, then its column, then the passenger (at red, green, yellow,
    /// blue or in the taxi), then the destination. Those with the passenger already delivered
    /// are included.
    fn states(&self) -> Vec<TaxiState> {
        let passengers = Landmark::ALL
            .map(Passenger::At)
            .into_iter()
            .chain([Passenger::InTaxi]);
        let mut states = Vec::with_capacity(500);
        for row in 0..Self::SIZE {
            for column in 0..Self::SIZE {
                for passenger in passengers.clone() {
                    for destination in Landmark::ALL {
                        states.push(TaxiState {
                            taxi: Cell::new(row, column),
                            passenger,
                            destination,
                        });
                    }
                }
            }
        }
        states
    }

    /// One transition: nothing about a step is left to chance.
    fn transitions(&self, state: &TaxiState, action: &TaxiAction) -> Vec<Transition<TaxiState>> {
        let (state, reward) = Self::outcome(*state, *action);
        vec![Transition {
            probability: 1.0,
            state,
            reward,
        }]
    }
}
