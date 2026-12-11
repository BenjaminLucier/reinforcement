//! Saving a learned table and loading it again: as plain entries, and with serde as JSON.
//! Run with `cargo run --example saving --features serde`.

use reinforcement::environments::{CliffWalking, Taxi, TaxiAction, TaxiState};
use reinforcement::{Learn, QLearning, QTable};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ANCHOR: entries
    let table = QLearning::new()
        .with_episodes(500)
        .learn(&mut CliffWalking::new())?;

    // One line per entry: row, column, direction and value.
    let lines: Vec<String> = table
        .entries()
        .map(|(cell, direction, value)| {
            format!("{} {} {direction:?} {value}", cell.row, cell.column)
        })
        .collect();
    println!("{} entries, the first: {}", lines.len(), lines[0]);

    // Built again from plain values, it is the same table.
    let entries = table
        .entries()
        .map(|(cell, direction, value)| (*cell, *direction, value));
    let loaded = QTable::from_entries(table.initial_value(), entries)?;
    assert_eq!(loaded, table);
    // ANCHOR_END: entries

    // ANCHOR: refused
    // A value that isn't finite, or a state and action listed twice, is refused.
    let start = CliffWalking::START;
    let up = reinforcement::environments::Direction::Up;
    assert!(QTable::from_entries(0.0, [(start, up, f64::NAN)]).is_err());
    assert!(QTable::from_entries(0.0, [(start, up, 1.0), (start, up, 2.0)]).is_err());
    // ANCHOR_END: refused

    // ANCHOR: serde
    let table = QLearning::new()
        .with_episodes(2_000)
        .learn(&mut Taxi::new())?;
    let json = serde_json::to_string(&table)?;

    // Loading checks every value, as `from_entries` does.
    let loaded: QTable<TaxiState, TaxiAction> = serde_json::from_str(&json)?;
    assert_eq!(loaded, table);
    // ANCHOR_END: serde
    println!(
        "{} bytes of JSON for {} entries",
        json.len(),
        table.entries().len()
    );
    assert!(json.starts_with(r#"{"initial_value":0.0,"entries":[{"state":"#));
    Ok(())
}
