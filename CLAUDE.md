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
- One feature, `serde`, optional and off by default. Everything must build and pass both with
  and without it; `just check` runs both, and CI's `Default features` job covers the build
  without it.

`just check` is the full gate.
