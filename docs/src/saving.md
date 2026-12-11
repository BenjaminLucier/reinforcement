# Saving

A learned `QTable` can outlive the process that learned it: learn once, then load the table in a
service or a game and act on it. There are two ways. `entries` and `from_entries` read a table out
as plain values and build it back, in any format and with no feature. With the `serde` feature, a
table whose states and actions are serde types saves and loads as one, in JSON or any other format
serde has.

```rust,ignore
{{#rustdoc_include ../../examples/saving.rs:entries}}
```

This prints `148 entries, the first: 3 0 Down -13.722415057255006`: the cell at row 3, column 0,
the direction down, and its value.

## Entries

`entries` lists every state and action the table has a value for, with the value. They come in
the order each was first given a value: as learning met them, or as `from_entries` was given them.
The same settings and seed give the same order on every machine, since the order doesn't depend on
how a hash map lays out its keys. `initial_value` is what everything else is worth.

`QTable::from_entries(initial_value, entries)` builds the table again, the same in every value and
as a policy. It checks what it is given:

```rust,ignore
{{#rustdoc_include ../../examples/saving.rs:refused}}
```

An initial value or a value that is NaN or infinite, or a state and action that come twice, which a
table never gives, is refused with `InvalidParameter`.

Two tables are equal when they have the same initial value and the same values for the same states
and actions, in whatever order those were met. A value equal to the initial one still counts as
held.

## With serde

Turn the feature on, and serde_json's `float_roundtrip` feature for JSON:

```sh
cargo add reinforcement --features serde
cargo add serde_json --features float_roundtrip
```

```rust,ignore
{{#rustdoc_include ../../examples/saving.rs:serde}}
```

The JSON is the initial value and a list of entries:

```json
{"initial_value":0.0,"entries":[{"state":...,"action":...,"value":...},...]}
```

No map is keyed by states, so formats whose keys must be strings, such as JSON, take a table with
any states. Loading checks every entry as `from_entries` does, and a bad one is an error of the
format's. serde_json reads back every number exactly as it wrote it only with `float_roundtrip`;
without it, a loaded value can differ in the last bit.

The `serde` feature also makes the built-in environments' states and actions, `Schedule`, `End`,
`Evaluation` and `Episode` serde types, so a learning curve or a report can be saved too.

## What isn't saved

Learners, agents, environments and bandits aren't serde types. A learner's settings are code, and
an environment is rebuilt with its constructor. Learning can't start from a saved table: a loaded
table is a policy to act on, not a learner to carry on.
