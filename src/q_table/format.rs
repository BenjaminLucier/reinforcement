//! A [`QTable`] saved with serde: a struct of its initial value and a sequence of entries, each
//! a struct of a state, an action and a value. No map is keyed by states, so formats whose keys
//! must be strings, such as JSON, take it as they take any other.

use std::hash::Hash;

use serde::de::Error as _;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::QTable;

/// One entry as it is written.
#[derive(Serialize)]
struct EntryOut<'a, S, A> {
    state: &'a S,
    action: &'a A,
    value: f64,
}

/// The entries as they are written: a sequence, in the table's order.
struct EntriesOut<'a, S, A>(&'a QTable<S, A>);

impl<S: Eq + Hash + Serialize, A: Eq + Hash + Serialize> Serialize for EntriesOut<'_, S, A> {
    fn serialize<Z: Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        serializer.collect_seq(self.0.entries().map(|(state, action, value)| EntryOut {
            state,
            action,
            value,
        }))
    }
}

/// Written as `{ initial_value, entries: [{ state, action, value }, ...] }`, the entries in the
/// order [`entries`](QTable::entries) gives them.
impl<S: Eq + Hash + Serialize, A: Eq + Hash + Serialize> Serialize for QTable<S, A> {
    fn serialize<Z: Serializer>(&self, serializer: Z) -> Result<Z::Ok, Z::Error> {
        let mut table = serializer.serialize_struct("QTable", 2)?;
        table.serialize_field("initial_value", &self.initial)?;
        table.serialize_field("entries", &EntriesOut(self))?;
        table.end()
    }
}

/// One entry as it is read.
#[derive(Deserialize)]
#[serde(rename = "Entry", deny_unknown_fields)]
struct EntryIn<S, A> {
    state: S,
    action: A,
    value: f64,
}

/// A table as it is read, before it is checked.
#[derive(Deserialize)]
#[serde(rename = "QTable", deny_unknown_fields)]
struct TableIn<S, A> {
    initial_value: f64,
    entries: Vec<EntryIn<S, A>>,
}

/// Read as it is written, and checked as [`from_entries`](QTable::from_entries) checks: a value
/// that isn't finite, or a state and action that come twice, is an error of the format's.
impl<'de, S, A> Deserialize<'de> for QTable<S, A>
where
    S: Eq + Hash + Clone + Deserialize<'de>,
    A: Eq + Hash + Clone + Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let table = TableIn::<S, A>::deserialize(deserializer)?;
        let entries = table
            .entries
            .into_iter()
            .map(|entry| (entry.state, entry.action, entry.value));
        QTable::from_entries(table.initial_value, entries).map_err(D::Error::custom)
    }
}
