//! Reinforcement learning for Rust.
//!
//! **Early development:** every `0.0.x` release may break the API.
//!
//! [The book](https://benjaminlucier.github.io/reinforcement/) explains each method, with its
//! maths, and when it fails.
//!
//! An [`Environment`] is what an agent acts in. An algorithm is two types: its settings, which
//! [`Learn`] by acting in an environment, and what learning returns, which is a [`Policy`]: it
//! picks the action to take in a state.
//!
//! ```
//! use reinforcement::environments::TicTacToe;
//! use reinforcement::{Learn, Sarsa, evaluate};
//!
//! // The agent plays X, against an opponent who plays at random.
//! let mut game = TicTacToe::new();
//! let policy = Sarsa::new().with_episodes(20_000).learn(&mut game)?;
//!
//! // A win is worth 1, a draw 0 and a loss -1.
//! let report = evaluate(&policy, &mut game, 1_000)?;
//! assert!(report.mean_return > 0.8);
//! # Ok::<(), reinforcement::ReinforcementError>(())
//! ```
//!
//! [`Sarsa`], [`QLearning`], [`ExpectedSarsa`], [`NStepSarsa`], [`DynaQ`], [`SarsaLambda`],
//! [`QLambda`], [`DoubleQLearning`] and [`MonteCarlo`] keep a value for every state and action
//! they meet, in a [`QTable`], so they are for environments with few enough states to list.
//! [`DynaQ`] also remembers what each action led to and replays it, which learns in fewer
//! episodes where an action always leads to the same place. [`SarsaLambda`] and [`QLambda`]
//! keep an eligibility trace of the actions taken in an episode, so a reward reaches the actions
//! that led to it in the same episode. [`DoubleQLearning`] keeps two tables, each learning from
//! the other's value of its own best action, so that noisy rewards don't make it overvalue an
//! action.
//!
//! When the caller owns the loop, as a game engine or a web service does, all but
//! `MonteCarlo` can learn a step at a time instead: `agent` on their settings returns an
//! [`Agent`], told each state and reward as it comes and asked for each action.
//!
//! [`evaluate`] measures how well a policy does, cutting an episode short at a cap on its steps
//! that [`Evaluator`] can change. A [`Recorder`](environments::Recorder) records the episodes
//! played through an environment, so learning can be watched as a learning curve.
//!
//! An environment whose rules can be read is a [`Model`]. [`ValueIteration`] and
//! [`PolicyIteration`] [`Plan`] from it, working out the best way to act without acting.
//! [`DynaQ`] needs no model: it plans from the one it learns by acting.
//!
//! [`bandits`] are for choosing among a few arms with no state, one pull at a time. They are
//! asked which arm to pull and told what it paid, so the caller runs the loop.
//!
//! A [`QTable`] can be kept past the process: [`entries`](QTable::entries) lists what it holds,
//! in the order it was first given each value, and [`QTable::from_entries`] builds it again.
//!
//! The same settings and seed give the same result on every machine.
//!
//! # Features
//!
//! - `serde`, off by default: [`QTable`], the states and actions of the [`environments`],
//!   [`Schedule`], [`End`], [`Evaluation`] and [`Episode`](environments::Episode) are `Serialize`
//!   and `Deserialize`. A table is written as its initial value and a sequence of entries, so it
//!   saves to JSON as to any other format, and loading it checks its values as
//!   [`QTable::from_entries`] does.

mod agent;
pub mod bandits;
mod double_q_learning;
mod dyna_q;
mod environment;
pub mod environments;
mod error;
mod evaluate;
mod expected_sarsa;
mod learn;
mod model;
mod monte_carlo;
mod n_step_sarsa;
mod plan;
mod planning;
mod policy;
mod policy_iteration;
mod q_lambda;
mod q_learning;
mod q_table;
mod random;
mod sarsa;
mod sarsa_lambda;
mod schedule;
mod tabular;
mod traces;
mod value_iteration;

pub use agent::Agent;
pub use double_q_learning::DoubleQLearning;
pub use dyna_q::DynaQ;
pub use environment::{End, Environment, Step};
pub use error::{ReinforcementError, Result};
pub use evaluate::{Evaluation, Evaluator, evaluate};
pub use expected_sarsa::ExpectedSarsa;
pub use learn::Learn;
pub use model::{Model, Transition};
pub use monte_carlo::MonteCarlo;
pub use n_step_sarsa::NStepSarsa;
pub use plan::Plan;
pub use policy::Policy;
pub use policy_iteration::PolicyIteration;
pub use q_lambda::QLambda;
pub use q_learning::QLearning;
pub use q_table::QTable;
pub use sarsa::Sarsa;
pub use sarsa_lambda::SarsaLambda;
pub use schedule::Schedule;
pub use value_iteration::ValueIteration;

/// Compiles the README's examples. One saves a table with serde, so they are compiled with the
/// `serde` feature only; `just check` runs the doc tests with it.
#[cfg(all(doctest, feature = "serde"))]
#[doc = include_str!("../README.md")]
struct Readme;
