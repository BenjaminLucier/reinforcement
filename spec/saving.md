---
code: [src/q_table.rs, src/q_table/format.rs]
tests: [tests/q_table_entries.rs, tests/serde.rs]
---
# Saving

A learned table is kept past the process and loaded again, the same in every value and as a
policy.

## How it works
`entries` lists every state and action the table has a value for, with the value, and
`initial_value` is what everything else is worth. `QTable::from_entries(initial_value, entries)`
builds a table from them. That needs no feature and no dependency, so a caller can keep a table
in any format they choose.

With the `serde` feature, off by default, `QTable<S, A>` is `Serialize` when `S` and `A` are, and
`Deserialize` when they are and are also `Clone`. It is written as a struct, `QTable`, of two
fields:

- `initial_value`: a number.
- `entries`: a sequence of structs, each `state`, `action` and `value`, in the order `entries`
  gives them.

In JSON a table over grid cells and directions is:

```json
{"initial_value":0.5,"entries":[{"state":{"row":2,"column":0},"action":"Up","value":-1.25}]}
```

No map is keyed by states, so formats whose map keys must be strings, such as JSON, take a table
as they take anything else. The states and actions are written as serde's derive writes them:
structs by field name, unit variants as their name, and other variants as a map of the name to
the contents, as `{"Move":"Down"}` for a taxi's move.

Loading reads the two fields and builds the table with `from_entries`, so it checks what that
checks, and a failure is an error of the format's.

With the feature, the environments' states and actions are serde types too: `Cell`, `Direction`,
`Tile`, `Landmark`, `Passenger`, `TaxiState`, `TaxiAction`, `Hand`, `Play`, `Mark` and `Board`.
`RandomWalk`'s state and tic-tac-toe's action are `usize`, and `TimeLimit` and `Recorder` use the
states and actions of the environment they wrap. So are the plain settings and reports:
`Schedule`, `End`, `Evaluation` and `Episode`.

## Rules
- `entries` gives each state and action in the order it was first given a value: as learning or
  planning met it, or as `from_entries` was given it. The same settings and seed give the same
  order on every machine, and a table built from a table's entries lists them in the same order.
  Saved twice, the same table gives the same text.
- A table built from another's entries and initial value holds the same values, bit for bit,
  takes the same action in every state from every list of actions, ties included, and evaluates
  the same.
- Two tables are equal when their initial values are equal and they hold the same values for the
  same states and actions. The order isn't compared. A value held that equals the initial value
  still counts: such a table isn't equal to one that doesn't hold it.
- What no entry holds is worth the initial value. No entries make an empty table.
- `from_entries` refuses an initial value or a value that is NaN or infinite, and a state and
  action that come twice, with `InvalidParameter` (`initial_value` or `entries`). It never takes
  the last of two: a table never lists a pair twice, so a duplicate means the data was changed.
- Loading with serde refuses the same, and also a missing field, an unknown one, or a value of the
  wrong type.

## Not obvious
serde_json only promises to read back every number exactly as it wrote it with its
`float_roundtrip` feature; without it, its reading of a number is close but not guaranteed to be
exact. The tests use the feature. It
writes NaN and the infinities as `null`, which loading refuses; a learned table holds neither.

The entries keep their order without the table sorting anything, so states and actions need no
`Ord`. The table keeps a list of its pairs beside its map, added to when a pair first gets a
value. Reading through `entries` costs a lookup per entry.

A struct can also be read from a sequence of its fields, as serde allows, so formats that write
structs without names load a table too.

Learners, agents, environments and bandits are not serde types. A learner's settings are code,
and an environment is rebuilt with its constructor. Learning can't yet start from a saved table:
a loaded table is a policy to act on.
