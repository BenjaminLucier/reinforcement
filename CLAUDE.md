# reinforcement

Traditional reinforcement learning in Rust: tabular methods and the environments to try them on.
No deep learning. A published library, so the public API and semver matter.

## Standards

This repo follows the logos plugin (`~/Code/logos/plugin`). Load the skill before touching
its area:

- `logos:rust`: edition, lints, layout, errors.
- `logos:open-source`: profile `rust-lib` (licences, CI, releases, GitHub settings).
- `logos:conventions`: 100 columns, justfile recipe names.
- `logos:testing`: what to test; the public API is tested in `tests/`, and `spec/` says how each
  feature behaves.

Sibling crates with the same shape: `~/Code/predict`, `~/Code/recommend`, `~/Code/evaluate`.

## Rules of the crate

- Few dependencies. Each one needs a reason written beside it in `Cargo.toml`.
- An algorithm is two types: its settings, which `Learn`, and what learning returns, which is a
  `Policy`.
- Planners `Plan` a `Model` and return a `QTable`. Bandits in `bandits` are ask-tell, with no
  environment and no loop of the crate's: `select` an arm, then `update` it with the reward.
- `Sarsa`, `QLearning`, `ExpectedSarsa`, `NStepSarsa`, `DynaQ`, `SarsaLambda`, `QLambda` and
  `DoubleQLearning` are also step-wise: `agent()` returns an `Agent` the caller drives with
  `start`, `step`, then `terminate` or `truncate`. `learn` is built on it. Each is a `Rule` of
  the one `Agent`. `MonteCarlo` isn't step-wise.
- The same settings and seed give the same result on every machine.
- Errors instead of panics or silent NaN, for anything an environment can hand back.
- Learners trust every episode to end: `TimeLimit` cuts one short. `evaluate` caps an episode at
  10,000 steps (`Evaluator::with_max_steps` changes it) and counts one cut there as truncated.
- One feature, `serde`, optional and off by default. Everything must build and pass both with
  and without it; `just check` runs both, and CI's `Default features` job covers the build
  without it.

## Documentation

- Docs and code change together: a change to behaviour, naming or design updates the book in
  `docs/` in the same commit.
- The book describes what's in the repository, not plans.
- `spec/` says how each feature behaves, rule by rule, for maintainers and the tests. The book
  explains it for users. Use the spec as source material for the book; don't copy it.
- Code shown in the book lives in `examples/`, pulled in with `{{#rustdoc_include}}` and
  `// ANCHOR:` comments, and each example `assert!`s what its page says. Examples run offline,
  in seconds, with fixed seeds.
- Maths in the book: `$...$` inline and `$$...$$` for display, rendered at build time by
  mdbook-katex, in the notation of the introduction; diagrams in Mermaid. Rustdoc has no maths,
  so doc comments use plain notation and link to the book.
- Links: book pages link to each other relatively; book to API docs uses docs.rs
  (`https://docs.rs/reinforcement/latest/reinforcement/...`); rustdoc to book uses
  `https://benjaminlucier.github.io/reinforcement/...`.
- `mdbook build docs` builds it; invalid TeX fails the build, and broken links show as warnings.

`just check` is the full gate.
