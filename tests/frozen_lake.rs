//! The rules of `FrozenLake`, and how well a learned way across it does.

mod common;

use common::First;
use reinforcement::environments::{Cell, Direction, FrozenLake, Tile, TimeLimit};
use reinforcement::{
    End, Environment, Learn, QLearning, ReinforcementError, Sarsa, Schedule, evaluate,
};

use Direction::{Down, Left, Right, Up};

fn firm() -> FrozenLake {
    FrozenLake::new().with_slippery(false)
}

#[test]
fn the_small_lake_is_four_by_four_with_four_holes() {
    let lake = FrozenLake::new();
    assert_eq!((lake.rows(), lake.columns()), (4, 4));
    assert_eq!(lake.start(), Cell::new(0, 0));
    assert_eq!(lake.tile(Cell::new(0, 0)), Some(Tile::Frozen));
    assert_eq!(lake.tile(Cell::new(3, 3)), Some(Tile::Goal));
    let holes: Vec<(usize, usize)> = (0..4)
        .flat_map(|row| (0..4).map(move |column| (row, column)))
        .filter(|&(row, column)| lake.tile(Cell::new(row, column)) == Some(Tile::Hole))
        .collect();
    assert_eq!(holes, [(1, 1), (1, 3), (2, 3), (3, 0)]);
    assert_eq!(lake.tile(Cell::new(4, 0)), None);
    assert_eq!(lake.tile(Cell::new(0, 4)), None);
}

#[test]
fn the_large_lake_is_eight_by_eight_with_ten_holes() {
    let lake = FrozenLake::eight_by_eight();
    assert_eq!((lake.rows(), lake.columns()), (8, 8));
    assert_eq!(lake.tile(Cell::new(7, 7)), Some(Tile::Goal));
    let holes = (0..8)
        .flat_map(|row| (0..8).map(move |column| Cell::new(row, column)))
        .filter(|&cell| lake.tile(cell) == Some(Tile::Hole))
        .count();
    assert_eq!(holes, 10);
}

#[test]
fn on_firm_ice_a_move_goes_where_it_is_aimed() {
    let mut lake = firm();
    assert_eq!(lake.reset(), Cell::new(0, 0));
    assert_eq!(lake.step(&Right).state, Cell::new(0, 1));
    assert_eq!(lake.step(&Right).state, Cell::new(0, 2));
    assert_eq!(lake.step(&Down).state, Cell::new(1, 2));
    assert_eq!(lake.step(&Left).state, Cell::new(1, 1));
}

#[test]
fn the_edges_stop_the_agent() {
    let mut lake = firm();
    lake.reset();
    let step = lake.step(&Up);
    assert_eq!(
        (step.state, step.reward, step.end),
        (Cell::new(0, 0), 0.0, None)
    );
    assert_eq!(lake.step(&Left).state, Cell::new(0, 0));
}

#[test]
fn a_hole_ends_the_episode_with_nothing() {
    let mut lake = firm();
    lake.reset();
    lake.step(&Right);
    let step = lake.step(&Down);
    assert_eq!(step.state, Cell::new(1, 1));
    assert_eq!(step.reward, 0.0);
    assert_eq!(step.end, Some(End::Terminated));
    assert_eq!(lake.actions(&step.state), Vec::<Direction>::new());
}

#[test]
fn the_goal_ends_the_episode_and_is_worth_one() {
    let mut lake = firm();
    lake.reset();
    let mut last = None;
    for direction in [Down, Down, Right, Right, Down, Right] {
        let step = lake.step(&direction);
        if let Some(before) = last.replace(step) {
            assert_eq!((before.reward, before.end), (0.0, None));
        }
    }
    let last = last.unwrap();
    assert_eq!(last.state, Cell::new(3, 3));
    assert_eq!((last.reward, last.end), (1.0, Some(End::Terminated)));
    assert_eq!(lake.actions(&last.state), Vec::<Direction>::new());
}

#[test]
fn on_slippery_ice_a_move_goes_as_aimed_or_to_either_side_a_third_of_the_time_each() {
    let mut lake = FrozenLake::from_rows(&["FFF", "FSF", "FFF", "FFG"])
        .unwrap()
        .with_seed(4);
    let (mut up, mut left, mut right) = (0, 0, 0);
    for _ in 0..3_000 {
        lake.reset();
        match lake.step(&Up).state {
            Cell { row: 0, column: 1 } => up += 1,
            Cell { row: 1, column: 0 } => left += 1,
            Cell { row: 1, column: 2 } => right += 1,
            cell => panic!("a move up went backwards, to {cell:?}"),
        }
    }
    for (name, count) in [("up", up), ("left", left), ("right", right)] {
        assert!((900..=1_100).contains(&count), "{name}: {count} of 3000");
    }
}

#[test]
fn the_same_seed_gives_the_same_slips() {
    let slips = |seed| {
        let mut lake = FrozenLake::new().with_seed(seed);
        lake.reset();
        (0..20)
            .map(|_| {
                lake.reset();
                lake.step(&Right).state
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(slips(1), slips(1));
    assert_ne!(slips(1), slips(2));
}

#[test]
fn a_lake_can_be_made_from_rows() {
    let lake = FrozenLake::from_rows(&["FFG", "HSF"]).unwrap();
    assert_eq!((lake.rows(), lake.columns()), (2, 3));
    assert_eq!(lake.start(), Cell::new(1, 1));
    assert_eq!(lake.tile(Cell::new(1, 0)), Some(Tile::Hole));
    assert_eq!(lake.tile(Cell::new(0, 2)), Some(Tile::Goal));
    assert_eq!(lake.tile(Cell::new(1, 1)), Some(Tile::Frozen));
}

#[test]
fn rows_that_make_no_lake_are_refused() {
    for rows in [
        &[][..],
        &[""],
        &["SFG", "FF"],
        &["SFG", "FXF"],
        &["SFG", "FSF"],
        &["FFG", "FFF"],
        &["SFF", "FFF"],
    ] {
        assert!(
            matches!(
                FrozenLake::from_rows(rows),
                Err(ReinforcementError::InvalidParameter { name: "rows", .. })
            ),
            "{rows:?}"
        );
    }
}

#[test]
fn on_firm_ice_the_shortest_way_is_learned() {
    let q_learning = QLearning::new().with_discount(0.9).with_episodes(2_000);
    let policy = q_learning.learn(&mut firm()).unwrap();
    let report = evaluate(&policy, &mut TimeLimit::new(firm(), 100), 5).unwrap();
    assert_eq!(report.mean_return, 1.0);
    // Six steps, each worth nine tenths of the one after: the first is worth 0.9^5.
    let start = Cell::new(0, 0);
    let best = Direction::ALL
        .iter()
        .map(|direction| policy.value(&start, direction))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!((best - 0.9_f64.powi(5)).abs() < 0.01, "{best}");
}

#[test]
fn on_slippery_ice_a_learned_way_gets_across_about_seven_times_in_ten() {
    let rate = Schedule::Linear {
        from: 0.1,
        to: 0.01,
        episodes: 20_000,
    };
    let sarsa = Sarsa::new()
        .with_learning_rate(rate)
        .with_discount(0.99)
        .with_episodes(20_000);
    let policy = sarsa.learn(&mut FrozenLake::new()).unwrap();

    // As Gymnasium sets it up: at most 100 steps, where the best there is gets about 0.74.
    let mut lake = TimeLimit::new(FrozenLake::new().with_seed(9), 100);
    let learned = evaluate(&policy, &mut lake, 5_000).unwrap().mean_return;
    let baseline = evaluate(&First, &mut lake, 5_000).unwrap().mean_return;
    println!("learned {learned:.3}, baseline {baseline:.3}");
    assert!(learned > 0.68 && learned < 0.78, "learned {learned}");
    assert!(baseline < 0.1, "baseline {baseline}");
}

#[test]
fn the_large_lake_is_learned_too() {
    let q_learning = QLearning::new().with_discount(0.99).with_episodes(50_000);
    let policy = q_learning.learn(&mut FrozenLake::eight_by_eight()).unwrap();
    let mut lake = TimeLimit::new(FrozenLake::eight_by_eight().with_seed(9), 200);
    let learned = evaluate(&policy, &mut lake, 2_000).unwrap().mean_return;
    println!("learned {learned:.3}");
    assert!(learned > 0.6, "learned {learned}");
}
