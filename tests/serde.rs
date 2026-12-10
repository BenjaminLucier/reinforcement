//! Saving a `QTable` with serde and loading it again, and the environments' states and actions.
#![cfg(feature = "serde")]

use std::fmt::Debug;
use std::hash::Hash;

use reinforcement::environments::{
    Blackjack, Board, Cell, CliffWalking, Direction, Episode, Hand, Landmark, Mark, Passenger,
    Play, Recorder, Taxi, TaxiAction, TaxiState, TicTacToe, Tile, TimeLimit,
};
use reinforcement::{
    End, Environment, Evaluation, Learn, Model, QLearning, QTable, Sarsa, Schedule, evaluate,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

/// `value` saved to JSON and loaded again.
fn round_trip<T: Serialize + DeserializeOwned>(value: &T) -> T {
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

/// Checks that `value` loads back equal and saves to the same text again.
fn round_trips<T: Serialize + DeserializeOwned + PartialEq + Debug>(value: &T) {
    let json = serde_json::to_string(value).unwrap();
    let loaded: T = serde_json::from_str(&json).unwrap();
    assert_eq!(&loaded, value);
    assert_eq!(serde_json::to_string(&loaded).unwrap(), json);
}

/// Checks that `loaded` holds every entry of `table`, bit for bit, in the same order.
fn same_bits<S: Eq + Hash + Debug, A: Eq + Hash + Debug>(
    loaded: &QTable<S, A>,
    table: &QTable<S, A>,
) {
    assert_eq!(
        loaded.initial_value().to_bits(),
        table.initial_value().to_bits()
    );
    assert_eq!(loaded.entries().len(), table.entries().len());
    for ((state, action, value), (s, a, v)) in loaded.entries().zip(table.entries()) {
        assert_eq!((state, action), (s, a));
        assert_eq!(value.to_bits(), v.to_bits(), "{state:?} {action:?}");
    }
}

#[test]
fn a_learned_taxi_table_loads_back_bit_for_bit() {
    let table = QLearning::new()
        .with_episodes(2_000)
        .with_initial_value(0.1)
        .learn(&mut Taxi::new())
        .unwrap();
    let json = serde_json::to_string(&table).unwrap();
    let loaded: QTable<TaxiState, TaxiAction> = serde_json::from_str(&json).unwrap();
    same_bits(&loaded, &table);
    assert_eq!(loaded, table);
    // Every state the model lists, tried or not, is worth the same.
    for state in Taxi::new().states() {
        for action in TaxiAction::ALL {
            let (got, want) = (loaded.value(&state, &action), table.value(&state, &action));
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
    assert_eq!(serde_json::to_string(&loaded).unwrap(), json);

    let taxi = || TimeLimit::new(Taxi::new().with_seed(3), 200);
    assert_eq!(
        evaluate(&loaded, &mut taxi(), 200).unwrap(),
        evaluate(&table, &mut taxi(), 200).unwrap()
    );
}

#[test]
fn values_that_print_long_load_back_bit_for_bit() {
    let awkward = [
        0.1,
        1.0 / 3.0,
        -2.0 / 7.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        5e-324,
        -0.0,
        0.300_000_000_000_000_04,
        1e300 / 7.0,
    ];
    let entries = awkward
        .iter()
        .enumerate()
        .map(|(state, &value)| (state, (), value));
    let table = QTable::from_entries(1.0 / 9.0, entries).unwrap();
    same_bits(&round_trip(&table), &table);
}

#[test]
fn tables_over_the_other_environments_load_back() {
    let game = Sarsa::new()
        .with_episodes(2_000)
        .learn(&mut TicTacToe::new())
        .unwrap();
    same_bits(&round_trip(&game), &game);

    let hands = QLearning::new()
        .with_episodes(2_000)
        .learn(&mut Blackjack::new())
        .unwrap();
    same_bits(&round_trip(&hands), &hands);

    let cliff = QLearning::new()
        .with_episodes(100)
        .learn(&mut Recorder::new(CliffWalking::new()))
        .unwrap();
    same_bits(&round_trip(&cliff), &cliff);
}

#[test]
fn the_json_of_a_table_is_its_initial_value_and_its_entries_in_order() {
    let table = QTable::from_entries(
        0.5,
        [
            (Cell::new(2, 0), Direction::Up, -1.25),
            (Cell::new(0, 1), Direction::Left, 3.0),
        ],
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&table).unwrap(),
        concat!(
            r#"{"initial_value":0.5,"entries":["#,
            r#"{"state":{"row":2,"column":0},"action":"Up","value":-1.25},"#,
            r#"{"state":{"row":0,"column":1},"action":"Left","value":3.0}"#,
            r#"]}"#,
        )
    );

    let taxi = QTable::from_entries(
        0.0,
        [(
            TaxiState {
                taxi: Cell::new(1, 2),
                passenger: Passenger::At(Landmark::Blue),
                destination: Landmark::Red,
            },
            TaxiAction::Move(Direction::Down),
            -1.0,
        )],
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&taxi).unwrap(),
        concat!(
            r#"{"initial_value":0.0,"entries":[{"state":{"taxi":{"row":1,"column":2},"#,
            r#""passenger":{"At":"Blue"},"destination":"Red"},"action":{"Move":"Down"},"#,
            r#""value":-1.0}]}"#,
        )
    );
}

#[test]
fn an_empty_table_loads_back() {
    let table: QTable<Cell, Direction> = QTable::from_entries(-3.0, []).unwrap();
    let json = serde_json::to_string(&table).unwrap();
    assert_eq!(json, r#"{"initial_value":-3.0,"entries":[]}"#);
    assert_eq!(round_trip(&table), table);
}

/// The error loading `json` as a table gives.
fn refused(json: &str) -> String {
    match serde_json::from_str::<QTable<u8, char>>(json) {
        Ok(table) => panic!("loaded {table:?} from {json}"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn a_value_that_isnt_finite_is_refused() {
    // serde_json writes NaN and the infinities as null, which isn't a number.
    refused(r#"{"initial_value":0.0,"entries":[{"state":0,"action":"a","value":null}]}"#);
    refused(r#"{"initial_value":null,"entries":[]}"#);
    // A number too large for an f64.
    refused(r#"{"initial_value":0.0,"entries":[{"state":0,"action":"a","value":1e400}]}"#);
    refused(r#"{"initial_value":-1e400,"entries":[]}"#);
}

#[test]
fn a_state_and_action_given_twice_are_refused() {
    let error = refused(concat!(
        r#"{"initial_value":0.0,"entries":["#,
        r#"{"state":0,"action":"a","value":1.0},"#,
        r#"{"state":0,"action":"a","value":2.0}]}"#,
    ));
    assert!(error.contains("only once"), "{error}");
}

#[test]
fn malformed_input_is_refused() {
    for json in [
        "",
        "[]",
        "{}",
        r#"{"initial_value":0.0}"#,
        r#"{"entries":[]}"#,
        r#"{"initial_value":"0","entries":[]}"#,
        r#"{"initial_value":0.0,"entries":{}}"#,
        r#"{"initial_value":0.0,"entries":[],"extra":1}"#,
        r#"{"initial_value":0.0,"entries":[{"state":0,"action":"a"}]}"#,
        r#"{"initial_value":0.0,"entries":[{"state":0,"action":"ab","value":1.0}]}"#,
        r#"{"initial_value":0.0,"entries":[{"state":-1,"action":"a","value":1.0}]}"#,
        r#"{"initial_value":0.0,"entries":[{"state":0,"action":"a","value":1.0,"x":0}]}"#,
        r#"{"initial_value":0.0,"entries":[[0,"a"]]}"#,
    ] {
        refused(json);
    }
}

#[test]
fn the_entries_may_also_be_written_as_sequences() {
    // A struct is also read from a sequence of its fields, as serde allows, so formats that
    // write structs without names load too.
    let table: QTable<u8, char> =
        serde_json::from_str(r#"[2.0,[[0,"a",1.5],{"state":1,"action":"b","value":-1.0}]]"#)
            .unwrap();
    assert_eq!(table.initial_value(), 2.0);
    assert_eq!(table.value(&0, &'a'), 1.5);
    assert_eq!(table.value(&1, &'b'), -1.0);
}

#[test]
fn the_grid_types_round_trip() {
    round_trips(&Cell::new(3, 11));
    for direction in Direction::ALL {
        round_trips(&direction);
    }
    for tile in [Tile::Frozen, Tile::Hole, Tile::Goal] {
        round_trips(&tile);
    }
    assert_eq!(
        serde_json::to_string(&Cell::new(3, 11)).unwrap(),
        r#"{"row":3,"column":11}"#
    );
    assert_eq!(
        serde_json::to_string(&Direction::Right).unwrap(),
        r#""Right""#
    );
}

#[test]
fn the_taxi_types_round_trip() {
    for landmark in Landmark::ALL {
        round_trips(&landmark);
        round_trips(&Passenger::At(landmark));
    }
    round_trips(&Passenger::InTaxi);
    for action in TaxiAction::ALL {
        round_trips(&action);
    }
    for state in Taxi::new().states() {
        round_trips(&state);
    }
}

#[test]
fn the_blackjack_types_round_trip() {
    for usable_ace in [false, true] {
        round_trips(&Hand {
            total: 17,
            dealer: 1,
            usable_ace,
        });
    }
    round_trips(&Play::Hit);
    round_trips(&Play::Stick);
}

#[test]
fn the_tic_tac_toe_types_round_trip() {
    round_trips(&Mark::X);
    round_trips(&Mark::O);
    let mut game = TicTacToe::new();
    let empty: Board = game.reset();
    round_trips(&empty);
    let played = game.step(&4).state;
    let loaded: Board = round_trip(&played);
    assert_eq!(loaded, played);
    assert_eq!(loaded.mark(4), Some(Mark::X));
    assert_eq!(loaded.free(), played.free());
}

#[test]
fn the_settings_and_reports_round_trip() {
    round_trips(&End::Terminated);
    round_trips(&End::Truncated);
    round_trips(&Schedule::Constant(0.1));
    round_trips(&Schedule::Linear {
        from: 0.5,
        to: 0.01,
        episodes: 1_000,
    });
    round_trips(&Schedule::Exponential {
        from: 1.0,
        to: 0.0,
        decay: 0.99,
    });
    round_trips(&Schedule::InverseVisits);

    let table = QLearning::new()
        .with_episodes(100)
        .learn(&mut CliffWalking::new())
        .unwrap();
    let mut cliff = Recorder::new(TimeLimit::new(CliffWalking::new(), 50));
    let report: Evaluation = evaluate(&table, &mut cliff, 3).unwrap();
    round_trips(&report);
    let episodes: Vec<Episode> = cliff.episodes().to_vec();
    assert_eq!(episodes.len(), 3);
    for episode in &episodes {
        round_trips(episode);
    }
}
