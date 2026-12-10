//! The rules of `CliffWalking`, and what SARSA and Q-learning each learn on it.

mod common;

use reinforcement::environments::{Cell, CliffWalking, Direction, TimeLimit};
use reinforcement::{
    End, Environment, ExpectedSarsa, Learn, Policy, QLearning, QTable, Sarsa, evaluate,
};

use Direction::{Down, Left, Right, Up};

/// Takes `moves` from the start and adds up the rewards.
fn walk(moves: &[Direction]) -> (f64, Option<End>, Cell) {
    let mut cliff = CliffWalking::new();
    cliff.reset();
    let (mut total, mut end, mut cell) = (0.0, None, CliffWalking::START);
    for direction in moves {
        let step = cliff.step(direction);
        total += step.reward;
        (end, cell) = (step.end, step.state);
    }
    (total, end, cell)
}

/// The cells `policy` passes through from the start, the start left out.
fn path(policy: &QTable<Cell, Direction>) -> Vec<Cell> {
    let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
    let mut cell = cliff.reset();
    let mut cells = Vec::new();
    loop {
        let actions = cliff.actions(&cell);
        let step = cliff.step(policy.act(&cell, &actions).unwrap());
        cells.push(step.state);
        if step.end.is_some() {
            return cells;
        }
        cell = step.state;
    }
}

#[test]
fn it_starts_in_the_bottom_left_corner() {
    let mut cliff = CliffWalking::new();
    assert_eq!(cliff.reset(), Cell::new(3, 0));
    assert_eq!(CliffWalking::default().reset(), CliffWalking::START);
    assert_eq!(cliff.actions(&Cell::new(3, 0)), Direction::ALL.to_vec());
}

#[test]
fn a_step_moves_one_cell_and_costs_one() {
    let (total, end, cell) = walk(&[Up, Up, Right, Down, Left]);
    assert_eq!(cell, Cell::new(2, 0));
    assert_eq!(total, -5.0);
    assert_eq!(end, None);
}

#[test]
fn a_move_into_a_wall_stays_put_and_still_costs_one() {
    let (total, _, cell) = walk(&[Left, Down]);
    assert_eq!(cell, CliffWalking::START);
    assert_eq!(total, -2.0);

    let (total, _, cell) = walk(&[Up, Up, Up, Up, Up]);
    assert_eq!(cell, Cell::new(0, 0));
    assert_eq!(total, -5.0);

    let (_, _, cell) = walk(
        &[Up; 1]
            .iter()
            .chain(&[Right; 14])
            .copied()
            .collect::<Vec<_>>(),
    );
    assert_eq!(cell, Cell::new(2, 11));
}

#[test]
fn the_cliff_is_the_bottom_row_between_the_start_and_the_goal() {
    let cliff: Vec<usize> = (0..12)
        .filter(|&column| CliffWalking::is_cliff(Cell::new(3, column)))
        .collect();
    assert_eq!(cliff, (1..=10).collect::<Vec<_>>());
    assert!(
        (0..3).all(|row| (0..12).all(|column| !CliffWalking::is_cliff(Cell::new(row, column))))
    );
}

#[test]
fn falling_off_costs_a_hundred_and_goes_back_to_the_start() {
    let (total, end, cell) = walk(&[Right]);
    assert_eq!((total, end, cell), (-100.0, None, CliffWalking::START));

    // From above the middle of the cliff.
    let (total, end, cell) = walk(&[Up, Right, Right, Right, Down]);
    assert_eq!((total, end, cell), (-104.0, None, CliffWalking::START));
}

#[test]
fn the_goal_ends_the_episode() {
    let mut edge = vec![Up];
    edge.extend([Right; 11]);
    edge.push(Down);
    let (total, end, cell) = walk(&edge);
    assert_eq!(cell, CliffWalking::GOAL);
    assert_eq!(end, Some(End::Terminated));
    // The shortest way: 13 steps.
    assert_eq!(total, -13.0);
    assert_eq!(CliffWalking::new().actions(&cell), Vec::<Direction>::new());
}

#[test]
fn the_way_round_by_the_top_takes_seventeen_steps() {
    let mut round = vec![Up; 3];
    round.extend([Right; 11]);
    round.extend([Down; 3]);
    let (total, end, _) = walk(&round);
    assert_eq!((total, end), (-17.0, Some(End::Terminated)));
}

#[test]
fn q_learning_learns_the_way_along_the_edge() {
    let q_learning = QLearning::new()
        .with_learning_rate(0.5)
        .with_episodes(2_000);
    let policy = q_learning.learn(&mut CliffWalking::new()).unwrap();
    let cells = path(&policy);
    assert_eq!(cells.len(), 13);
    assert_eq!(cells.last(), Some(&CliffWalking::GOAL));
    // All but the last of its cells are in the row right above the cliff.
    assert_eq!(cells.iter().filter(|cell| cell.row == 2).count(), 12);

    let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
    let report = evaluate(&policy, &mut cliff, 3).unwrap();
    assert_eq!(report.mean_return, -13.0);
    assert_eq!(report.truncated, 0);
}

#[test]
fn sarsa_and_expected_sarsa_learn_to_keep_away_from_the_edge() {
    let sarsa = Sarsa::new().learn(&mut CliffWalking::new()).unwrap();
    let expected = ExpectedSarsa::new()
        .learn(&mut CliffWalking::new())
        .unwrap();
    for (name, policy) in [("sarsa", sarsa), ("expected sarsa", expected)] {
        let cells = path(&policy);
        assert_eq!(cells.last(), Some(&CliffWalking::GOAL), "{name}");
        // A row further from the edge than the shortest way, at a cost of two more steps.
        assert_eq!(cells.len(), 15, "{name}");
        assert!(
            cells
                .iter()
                .all(|cell| cell.row < 2 || !(1..=10).contains(&cell.column)),
            "{name}: {cells:?}"
        );
    }
}
