//! Reading a `QTable` out with `entries` and `initial_value`, and building it back with
//! `from_entries`.

use reinforcement::environments::{
    Cell, CliffWalking, Direction, Taxi, TaxiAction, TaxiState, TimeLimit,
};
use reinforcement::{
    Environment, Learn, Model, Plan, Policy, QLearning, QTable, ReinforcementError, Sarsa,
    ValueIteration, evaluate,
};

/// A driver learned on `Taxi`, with an initial value that isn't 0.
fn learned() -> QTable<TaxiState, TaxiAction> {
    QLearning::new()
        .with_episodes(2_000)
        .with_initial_value(0.5)
        .learn(&mut Taxi::new())
        .unwrap()
}

/// `table` read out and built back.
fn rebuilt<S: Clone + Eq + std::hash::Hash, A: Clone + Eq + std::hash::Hash>(
    table: &QTable<S, A>,
) -> QTable<S, A> {
    let entries = table
        .entries()
        .map(|(state, action, value)| (state.clone(), action.clone(), value));
    QTable::from_entries(table.initial_value(), entries).unwrap()
}

#[test]
fn a_rebuilt_table_has_every_value_bit_for_bit() {
    let table = learned();
    let copy = rebuilt(&table);
    assert_eq!(copy, table);
    assert_eq!(copy.initial_value().to_bits(), 0.5_f64.to_bits());
    assert_eq!(copy.n_states(), table.n_states());
    assert_eq!(copy.entries().len(), table.entries().len());

    let taxi = Taxi::new();
    for state in taxi.states() {
        for action in TaxiAction::ALL {
            assert_eq!(
                copy.value(&state, &action).to_bits(),
                table.value(&state, &action).to_bits(),
                "{state:?} {action:?}"
            );
        }
    }
}

#[test]
fn a_rebuilt_table_acts_the_same_in_every_state() {
    let table = learned();
    let copy = rebuilt(&table);
    let taxi = Taxi::new();
    for state in taxi.states() {
        // Every action list, the full one and each one with an action left out, so ties among
        // the rest are settled the same way too.
        let all = taxi.actions(&state);
        assert_eq!(copy.act(&state, &all), table.act(&state, &all), "{state:?}");
        for left_out in 0..all.len() {
            let mut some = all.clone();
            some.remove(left_out);
            assert_eq!(
                copy.act(&state, &some),
                table.act(&state, &some),
                "{state:?}"
            );
        }
    }
}

#[test]
fn a_rebuilt_table_evaluates_the_same() {
    let table = learned();
    let copy = rebuilt(&table);
    // Cut short, in case some start was never learned well enough to deliver from.
    let taxi = || TimeLimit::new(Taxi::new().with_seed(7), 200);
    let original = evaluate(&table, &mut taxi(), 500).unwrap();
    let again = evaluate(&copy, &mut taxi(), 500).unwrap();
    assert_eq!(again, original);
}

#[test]
fn entries_come_in_the_order_first_met_and_keep_it_through_a_rebuild() {
    let cliff = || {
        Sarsa::new()
            .with_episodes(200)
            .learn(&mut CliffWalking::new())
            .unwrap()
    };
    let (first, second) = (cliff(), cliff());
    let listed = |table: &QTable<Cell, Direction>| -> Vec<(Cell, Direction, u64)> {
        table
            .entries()
            .map(|(cell, direction, value)| (*cell, *direction, value.to_bits()))
            .collect()
    };
    // The same settings and seed give the same order, not just the same values.
    assert_eq!(listed(&first), listed(&second));
    assert_eq!(listed(&rebuilt(&first)), listed(&first));

    // The first entry is the first action learned from: one taken at the start.
    let start = CliffWalking::new().reset();
    assert_eq!(first.entries().next().unwrap().0, &start);
}

#[test]
fn entries_given_in_any_order_build_an_equal_table() {
    let table = learned();
    let mut entries: Vec<_> = table.entries().map(|(s, a, v)| (*s, *a, v)).collect();
    entries.reverse();
    let reversed = QTable::from_entries(table.initial_value(), entries.clone()).unwrap();
    assert_eq!(reversed, table);
    let order: Vec<_> = reversed.entries().map(|(s, a, v)| (*s, *a, v)).collect();
    assert_eq!(order, entries);
}

#[test]
fn a_planned_table_rebuilds_too() {
    let table = ValueIteration::new().plan(&CliffWalking::new()).unwrap();
    assert_eq!(table.initial_value(), 0.0);
    assert_eq!(rebuilt(&table), table);
}

#[test]
fn an_empty_table_is_worth_its_initial_value_everywhere() {
    let table: QTable<u8, char> = QTable::from_entries(-2.5, []).unwrap();
    assert_eq!(table.n_states(), 0);
    assert_eq!(table.entries().len(), 0);
    assert_eq!(table.initial_value(), -2.5);
    assert_eq!(table.value(&3, &'x'), -2.5);
    assert_eq!(table.act(&3, &['a', 'b']), Some(&'a'));
    assert_eq!(table.act(&3, &[]), None);
    assert_eq!(rebuilt(&table), table);
    assert_ne!(QTable::<u8, char>::from_entries(0.0, []).unwrap(), table);
}

#[test]
fn what_no_entry_holds_is_worth_the_initial_value() {
    let table = QTable::from_entries(1.0, [(0_u8, 'a', 3.0), (1, 'b', -1.0)]).unwrap();
    assert_eq!(table.value(&0, &'a'), 3.0);
    assert_eq!(table.value(&0, &'b'), 1.0);
    assert_eq!(table.value(&1, &'a'), 1.0);
    assert_eq!(table.value(&9, &'z'), 1.0);
    assert_eq!(table.n_states(), 2);
    // 'b' in state 1 is worth less than the untried 'a'.
    assert_eq!(table.act(&1, &['b', 'a']), Some(&'a'));
}

#[test]
fn ties_go_to_the_action_listed_first() {
    let table = QTable::from_entries(0.0, [(0_u8, 'a', 2.0), (0, 'b', 2.0)]).unwrap();
    assert_eq!(table.act(&0, &['a', 'b']), Some(&'a'));
    assert_eq!(table.act(&0, &['b', 'a']), Some(&'b'));
    assert_eq!(rebuilt(&table).act(&0, &['b', 'a']), Some(&'b'));
}

#[test]
fn a_value_held_equal_to_the_initial_one_still_counts() {
    let held = QTable::from_entries(0.0, [(0_u8, 'a', 0.0)]).unwrap();
    let empty = QTable::from_entries(0.0, []).unwrap();
    assert_eq!(held.value(&0, &'a'), empty.value(&0, &'a'));
    assert_ne!(held, empty);
}

/// The name and reason of an `InvalidParameter`.
fn refused(result: reinforcement::Result<QTable<u8, char>>) -> (&'static str, &'static str) {
    match result {
        Err(ReinforcementError::InvalidParameter { name, reason }) => (name, reason),
        other => panic!("expected an invalid parameter, got {other:?}"),
    }
}

#[test]
fn a_value_that_isnt_finite_is_refused() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (name, _) = refused(QTable::from_entries(0.0, [(0, 'a', 1.0), (1, 'a', bad)]));
        assert_eq!(name, "entries");
        let (name, _) = refused(QTable::from_entries(bad, []));
        assert_eq!(name, "initial_value");
    }
}

#[test]
fn a_state_and_action_given_twice_are_refused() {
    let (name, reason) = refused(QTable::from_entries(0.0, [(0, 'a', 1.0), (0, 'a', 1.0)]));
    assert_eq!(name, "entries");
    assert!(reason.contains("only once"), "{reason}");
    // The same action in another state, or another action in the same state, is fine.
    assert!(QTable::from_entries(0.0, [(0_u8, 'a', 1.0), (1, 'a', 1.0), (0, 'b', 1.0)]).is_ok());
}
