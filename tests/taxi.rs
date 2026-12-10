//! The rules of `Taxi`, and how well a learned driver does.

use reinforcement::environments::{
    Cell, Direction, Landmark, Passenger, Taxi, TaxiAction, TaxiState, TimeLimit,
};
use reinforcement::{End, Environment, Learn, QLearning, Sarsa, Step, evaluate};

use Direction::{Down, Left, Right, Up};
use TaxiAction::{DropOff, Move, PickUp};

/// A taxi that always starts at `taxi`, with the passenger at yellow and bound for green.
fn from(taxi: Cell) -> Taxi {
    Taxi::new().with_start(TaxiState {
        taxi,
        passenger: Passenger::At(Landmark::Yellow),
        destination: Landmark::Green,
    })
}

/// Takes `actions` from the start and returns the last step.
fn drive(taxi: &mut Taxi, actions: &[TaxiAction]) -> Step<TaxiState> {
    taxi.reset();
    let mut last = None;
    for action in actions {
        last = Some(taxi.step(action));
    }
    last.unwrap()
}

#[test]
fn the_landmarks_are_in_three_corners_and_the_bottom_row() {
    let cells: Vec<Cell> = Landmark::ALL
        .iter()
        .map(|landmark| landmark.cell())
        .collect();
    assert_eq!(
        cells,
        [
            Cell::new(0, 0),
            Cell::new(0, 4),
            Cell::new(4, 0),
            Cell::new(4, 3)
        ]
    );
}

#[test]
fn an_episode_starts_with_the_passenger_waiting_and_bound_elsewhere() {
    let mut taxi = Taxi::new().with_seed(3);
    let mut seen = std::collections::HashSet::new();
    for _ in 0..5_000 {
        let state = taxi.reset();
        assert!(state.taxi.row < 5 && state.taxi.column < 5);
        let Passenger::At(waiting) = state.passenger else {
            panic!("the passenger starts on board");
        };
        assert_ne!(waiting, state.destination);
        assert!(!state.is_delivered());
        seen.insert(state);
    }
    // 25 cells, 4 landmarks to wait at, and 3 others to go to.
    assert_eq!(seen.len(), 300);
}

#[test]
fn the_same_seed_gives_the_same_starts() {
    let starts = |seed| {
        let mut taxi = Taxi::new().with_seed(seed);
        (0..10).map(|_| taxi.reset()).collect::<Vec<_>>()
    };
    assert_eq!(starts(1), starts(1));
    assert_ne!(starts(1), starts(2));
}

#[test]
fn a_fixed_start_is_where_every_episode_starts() {
    let mut taxi = from(Cell::new(2, 2));
    for _ in 0..3 {
        let state = taxi.reset();
        assert_eq!(state.taxi, Cell::new(2, 2));
        assert_eq!(state.passenger, Passenger::At(Landmark::Yellow));
        assert_eq!(state.destination, Landmark::Green);
        taxi.step(&Move(Up));
    }
}

#[test]
fn a_move_drives_one_cell_and_costs_one() {
    let mut taxi = from(Cell::new(2, 2));
    for (direction, cell) in [
        (Up, Cell::new(1, 2)),
        (Right, Cell::new(2, 3)),
        (Down, Cell::new(3, 2)),
        (Left, Cell::new(2, 1)),
    ] {
        let step = drive(&mut taxi, &[Move(direction)]);
        assert_eq!(step.state.taxi, cell);
        assert_eq!((step.reward, step.end), (-1.0, None));
    }
}

#[test]
fn the_edges_and_the_walls_stop_the_taxi() {
    let stays = |cell, direction| {
        let step = drive(&mut from(cell), &[Move(direction)]);
        assert_eq!(step.state.taxi, cell, "{direction:?} from {cell:?}");
        assert_eq!(step.reward, -1.0);
    };
    stays(Cell::new(0, 0), Up);
    stays(Cell::new(0, 0), Left);
    stays(Cell::new(4, 4), Down);
    stays(Cell::new(4, 4), Right);
    // The wall in the top two rows, between the second and third columns.
    stays(Cell::new(0, 1), Right);
    stays(Cell::new(1, 2), Left);
    // The two walls in the bottom two rows.
    stays(Cell::new(3, 0), Right);
    stays(Cell::new(4, 1), Left);
    stays(Cell::new(4, 2), Right);
    stays(Cell::new(3, 3), Left);

    let walled = (0..5)
        .flat_map(|row| (0..5).map(move |column| Cell::new(row, column)))
        .filter(|&cell| Taxi::is_walled(cell))
        .count();
    assert_eq!(walled, 6);
    // The middle row has no walls.
    assert_eq!(
        drive(&mut from(Cell::new(2, 0)), &[Move(Right); 4])
            .state
            .taxi,
        Cell::new(2, 4)
    );
}

#[test]
fn picking_up_works_only_where_the_passenger_waits() {
    let step = drive(&mut from(Cell::new(4, 0)), &[PickUp]);
    assert_eq!(step.state.passenger, Passenger::InTaxi);
    assert_eq!((step.reward, step.end), (-1.0, None));

    // At another landmark, and nowhere in particular.
    for cell in [Cell::new(0, 0), Cell::new(2, 2)] {
        let step = drive(&mut from(cell), &[PickUp]);
        assert_eq!(step.state.passenger, Passenger::At(Landmark::Yellow));
        assert_eq!((step.reward, step.end), (-10.0, None));
    }
    // Already on board.
    assert_eq!(
        drive(&mut from(Cell::new(4, 0)), &[PickUp, PickUp]).reward,
        -10.0
    );
}

#[test]
fn dropping_off_at_the_destination_is_worth_twenty_and_ends_the_episode() {
    let mut way = vec![PickUp, Move(Up), Move(Up)];
    way.extend([Move(Right); 4]);
    way.extend([Move(Up), Move(Up), DropOff]);
    let mut taxi = from(Cell::new(4, 0));
    let step = drive(&mut taxi, &way);
    assert_eq!(step.state.taxi, Cell::new(0, 4));
    assert_eq!(step.state.passenger, Passenger::At(Landmark::Green));
    assert!(step.state.is_delivered());
    assert_eq!((step.reward, step.end), (20.0, Some(End::Terminated)));
    assert_eq!(taxi.actions(&step.state), Vec::<TaxiAction>::new());
}

#[test]
fn dropping_off_at_another_landmark_leaves_the_passenger_there() {
    let step = drive(
        &mut from(Cell::new(4, 0)),
        &[PickUp, Move(Up), Move(Up), Move(Up), Move(Up), DropOff],
    );
    assert_eq!(step.state.passenger, Passenger::At(Landmark::Red));
    assert_eq!((step.reward, step.end), (-1.0, None));
}

#[test]
fn dropping_off_with_nobody_on_board_or_away_from_a_landmark_costs_ten() {
    let step = drive(&mut from(Cell::new(0, 4)), &[DropOff]);
    assert_eq!((step.reward, step.end), (-10.0, None));

    let step = drive(&mut from(Cell::new(4, 0)), &[PickUp, Move(Up), DropOff]);
    assert_eq!(step.state.passenger, Passenger::InTaxi);
    assert_eq!((step.reward, step.end), (-10.0, None));
}

#[test]
fn a_learned_driver_delivers_every_passenger() {
    let q_learning = QLearning::new();
    let sarsa = Sarsa::new();
    for (name, policy) in [
        ("q-learning", q_learning.learn(&mut Taxi::new()).unwrap()),
        ("sarsa", sarsa.learn(&mut Taxi::new()).unwrap()),
    ] {
        // As Gymnasium sets it up: at most 200 steps.
        let mut taxi = TimeLimit::new(Taxi::new().with_seed(9), 200);
        let report = evaluate(&policy, &mut taxi, 5_000).unwrap();
        println!("{name} {report}");
        assert_eq!(report.truncated, 0, "{name}");
        // A delivery takes 13 steps on average from a random start: 20 less 12.
        assert!(
            report.mean_return > 7.5 && report.mean_return < 8.5,
            "{name} {report}"
        );
    }
}

#[test]
fn from_a_fixed_start_the_shortest_delivery_is_learned() {
    // Pick up at yellow and drive eight cells to green: nine steps and the drop-off, worth 20
    // less 9.
    let mut taxi = from(Cell::new(4, 0));
    let policy = QLearning::new().with_episodes(3_000).learn(&mut taxi);
    let policy = policy.unwrap();
    let report = evaluate(&policy, &mut TimeLimit::new(taxi, 200), 1).unwrap();
    assert_eq!(report.mean_return, 11.0);
}
