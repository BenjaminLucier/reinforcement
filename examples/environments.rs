//! Environments: writing your own, and a built-in one with a layout of your own.
//! Run with `cargo run --example environments`.

use reinforcement::environments::{Cell, FrozenLake, Tile};
// ANCHOR: corridor
use reinforcement::{End, Environment, Learn, Policy, Sarsa, Step, evaluate};

/// A corridor of five squares, 0 to 4. The agent starts on the left, and the exit is on the right.
struct Corridor {
    position: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Move {
    Left,
    Right,
}

impl Environment for Corridor {
    type State = u8;
    type Action = Move;

    fn reset(&mut self) -> u8 {
        self.position = 0;
        self.position
    }

    fn actions(&self, _state: &u8) -> Vec<Move> {
        vec![Move::Left, Move::Right]
    }

    fn step(&mut self, action: &Move) -> Step<u8> {
        match action {
            Move::Left => self.position = self.position.saturating_sub(1),
            Move::Right => self.position += 1,
        }
        // Every step costs 1, so the shortest way out is the best.
        let end = (self.position == 4).then_some(End::Terminated);
        Step {
            state: self.position,
            reward: -1.0,
            end,
        }
    }
}
// ANCHOR_END: corridor

fn main() -> reinforcement::Result<()> {
    // ANCHOR: learn
    let mut corridor = Corridor { position: 0 };
    let policy = Sarsa::new().with_episodes(500).learn(&mut corridor)?;

    let report = evaluate(&policy, &mut corridor, 1)?;
    println!("{report}");
    // ANCHOR_END: learn
    assert_eq!(
        policy.act(&0, &[Move::Left, Move::Right]),
        Some(&Move::Right)
    );
    // Four steps right, each costing 1.
    assert_eq!(report.mean_return, -4.0);

    // ANCHOR: lake
    // S is the start, F ice, H a hole and G the goal.
    let lake = FrozenLake::from_rows(&["SFFH", "FHFF", "FFFG"])?.with_slippery(false);
    assert_eq!(lake.tile(Cell::new(1, 1)), Some(Tile::Hole));
    // ANCHOR_END: lake
    assert_eq!((lake.rows(), lake.columns()), (3, 4));
    assert!(FrozenLake::from_rows(&["SFF", "FG"]).is_err());
    Ok(())
}
