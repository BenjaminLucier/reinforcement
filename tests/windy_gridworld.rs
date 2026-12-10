//! The rules of `WindyGridworld`, and the shortest way across it.

use reinforcement::environments::{Cell, Direction, TimeLimit, WindyGridworld};
use reinforcement::{End, Environment, Learn, Policy, QLearning, Sarsa, evaluate};

use Direction::{Down, Left, Right, Up};

/// Takes `moves` from the start and returns each cell reached, and the last step's ending.
fn walk(moves: &[Direction]) -> (Vec<Cell>, Option<End>) {
    let mut grid = WindyGridworld::new();
    grid.reset();
    let mut end = None;
    let cells = moves
        .iter()
        .map(|direction| {
            let step = grid.step(direction);
            assert_eq!(step.reward, -1.0);
            end = step.end;
            step.state
        })
        .collect();
    (cells, end)
}

#[test]
fn it_starts_at_the_left_of_the_middle_row() {
    let mut grid = WindyGridworld::new();
    assert_eq!(grid.reset(), Cell::new(3, 0));
    assert_eq!(WindyGridworld::default().reset(), WindyGridworld::START);
    assert_eq!(grid.actions(&Cell::new(3, 0)), Direction::ALL.to_vec());
}

#[test]
fn the_wind_blows_in_the_middle_columns() {
    let wind: Vec<usize> = (0..11).map(WindyGridworld::wind).collect();
    assert_eq!(wind, [0, 0, 0, 1, 1, 1, 2, 2, 1, 0, 0]);
}

#[test]
fn where_there_is_no_wind_a_step_moves_one_cell() {
    let (cells, end) = walk(&[Up, Right, Down, Down, Left]);
    assert_eq!(
        cells,
        [
            Cell::new(2, 0),
            Cell::new(2, 1),
            Cell::new(3, 1),
            Cell::new(4, 1),
            Cell::new(4, 0)
        ]
    );
    assert_eq!(end, None);
}

#[test]
fn a_move_is_blown_up_by_the_wind_of_the_column_it_leaves() {
    let (cells, _) = walk(&[Right, Right, Right, Right, Right]);
    // The fourth move leaves a column with no wind, and the fifth one with a wind of 1.
    assert_eq!(cells[2], Cell::new(3, 3));
    assert_eq!(cells[3], Cell::new(2, 4));
    assert_eq!(cells[4], Cell::new(1, 5));
}

#[test]
fn the_edges_stop_the_agent() {
    let (cells, _) = walk(&[
        Left, Up, Up, Up, Up, Down, Down, Down, Down, Down, Down, Down,
    ]);
    assert_eq!(cells[0], Cell::new(3, 0));
    assert_eq!(cells[4], Cell::new(0, 0));
    assert_eq!(cells[11], Cell::new(6, 0));

    // Blown against the top edge, and on along it.
    let (cells, _) = walk(&[Right; 12]);
    assert_eq!(cells[5], Cell::new(0, 6));
    assert_eq!(cells[6], Cell::new(0, 7));
    assert_eq!(cells[11], Cell::new(0, 9));
}

#[test]
fn a_move_down_against_the_bottom_edge_cancels_a_wind_of_one() {
    // Down the first column to the bottom, then along it into the wind.
    let (cells, _) = walk(&[Down, Down, Down, Right, Right, Right, Down, Right]);
    assert_eq!(cells[5], Cell::new(6, 3));
    assert_eq!(cells[6], Cell::new(6, 3));
    assert_eq!(cells[7], Cell::new(5, 4));
}

#[test]
fn the_shortest_way_overshoots_and_comes_back_in_fifteen_steps() {
    let mut way = vec![Right; 9];
    way.extend([Down; 4]);
    way.extend([Left; 2]);
    let (cells, end) = walk(&way);
    assert_eq!(cells.len(), 15);
    assert_eq!(cells.last(), Some(&WindyGridworld::GOAL));
    assert_eq!(end, Some(End::Terminated));
    assert_eq!(
        WindyGridworld::new().actions(&WindyGridworld::GOAL),
        Vec::<Direction>::new()
    );
}

#[test]
fn nothing_shorter_than_fifteen_steps_is_learned() {
    // Nothing is random in the grid, so a learning rate of 1 gives exact values.
    let q_learning = QLearning::new().with_learning_rate(1.0);
    let table = q_learning.learn(&mut WindyGridworld::new()).unwrap();
    let start = WindyGridworld::START;
    let best = table.act(&start, &Direction::ALL).unwrap();
    assert_eq!(table.value(&start, best), -15.0);

    let mut grid = TimeLimit::new(WindyGridworld::new(), 100);
    let report = evaluate(&table, &mut grid, 2).unwrap();
    assert_eq!(report.mean_return, -15.0);
    assert_eq!(report.truncated, 0);
}

#[test]
fn sarsa_learns_a_way_across_too() {
    let sarsa = Sarsa::new().with_learning_rate(0.5);
    let policy = sarsa.learn(&mut WindyGridworld::new()).unwrap();
    let mut grid = TimeLimit::new(WindyGridworld::new(), 100);
    let report = evaluate(&policy, &mut grid, 1).unwrap();
    println!("sarsa {}", report.mean_return);
    assert_eq!(report.truncated, 0);
    assert!(report.mean_return >= -17.0, "{}", report.mean_return);
}
