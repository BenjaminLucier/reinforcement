//! What `NStepSarsa` checks, learns and returns.

mod common;

use std::hash::Hash;

use common::{Corridor, Endless, MOVES, Move, OneStep};
use reinforcement::environments::{
    Cell, CliffWalking, Direction, RandomWalk, Taxi, TicTacToe, TimeLimit, WindyGridworld,
};
use reinforcement::{
    End, Environment, Learn, Model, MonteCarlo, NStepSarsa, Policy, QTable, ReinforcementError,
    Sarsa, Schedule, Step, evaluate,
};

/// Plays the same episodes over and over, in turn, whatever is done. Each episode starts in
/// state 0 and is a list of the states it moves to and the reward for each move. The last move
/// terminates it. There is one action.
struct Script {
    episodes: Vec<Vec<(u8, f64)>>,
    episode: usize,
    step: usize,
}

impl Script {
    fn new(episodes: Vec<Vec<(u8, f64)>>) -> Self {
        Self {
            episodes,
            episode: 0,
            step: 0,
        }
    }
}

impl Environment for Script {
    type State = u8;
    type Action = ();

    fn reset(&mut self) -> u8 {
        if self.step > 0 {
            self.episode = (self.episode + 1) % self.episodes.len();
        }
        self.step = 0;
        0
    }

    fn actions(&self, _state: &u8) -> Vec<()> {
        vec![()]
    }

    fn step(&mut self, _action: &()) -> Step<u8> {
        let moves = &self.episodes[self.episode];
        let (state, reward) = moves[self.step];
        self.step += 1;
        let end = (self.step == moves.len()).then_some(End::Terminated);
        Step { state, reward, end }
    }
}

/// From state 0 to 1 and back to 0, then out: rewards 1, 2 and 3. Then straight out from 0,
/// for 1: an episode shorter than 2 steps.
fn script() -> Script {
    Script::new(vec![vec![(1, 1.0), (0, 2.0), (9, 3.0)], vec![(9, 1.0)]])
}

/// Every value in `table` for the states a model lists, as bits, to compare exactly.
fn bits<M>(table: &QTable<M::State, M::Action>, model: &M) -> Vec<u64>
where
    M: Model,
    M::State: Eq + Hash,
    M::Action: Eq + Hash,
{
    let mut bits = Vec::new();
    for state in model.states() {
        for action in model.actions(&state) {
            bits.push(table.value(&state, &action).to_bits());
        }
    }
    bits
}

#[test]
fn one_step_gives_the_same_table_as_sarsa() {
    // Cut short or not, by visits or not, a schedule or a number: bit for bit the same.
    let settings = [
        (Schedule::Constant(0.1), Schedule::Constant(0.1), 1.0),
        (
            Schedule::InverseVisits,
            Schedule::Linear {
                from: 0.5,
                to: 0.01,
                episodes: 300,
            },
            0.9,
        ),
    ];
    for (rate, epsilon, discount) in settings {
        let n_step = NStepSarsa::new()
            .with_steps(1)
            .with_learning_rate(rate)
            .with_epsilon(epsilon)
            .with_discount(discount)
            .with_episodes(500)
            .with_seed(3);
        let sarsa = Sarsa::new()
            .with_learning_rate(rate)
            .with_epsilon(epsilon)
            .with_discount(discount)
            .with_episodes(500)
            .with_seed(3);

        let cliff = || TimeLimit::new(CliffWalking::new(), 30);
        let ours = n_step.learn(&mut cliff()).unwrap();
        let theirs = sarsa.learn(&mut cliff()).unwrap();
        let model = CliffWalking::new();
        assert!(ours.value(&CliffWalking::START, &Direction::Up) != 0.0);
        assert_eq!(bits(&ours, &model), bits(&theirs, &model), "cliff {rate:?}");

        let windy = || TimeLimit::new(WindyGridworld::new(), 50);
        let ours = n_step.learn(&mut windy()).unwrap();
        let theirs = sarsa.learn(&mut windy()).unwrap();
        let model = WindyGridworld::new();
        assert_eq!(bits(&ours, &model), bits(&theirs, &model), "windy {rate:?}");

        let taxi = || TimeLimit::new(Taxi::new(), 200);
        let ours = n_step.learn(&mut taxi()).unwrap();
        let theirs = sarsa.learn(&mut taxi()).unwrap();
        let model = Taxi::new();
        assert_eq!(bits(&ours, &model), bits(&theirs, &model), "taxi {rate:?}");
    }
}

#[test]
fn two_steps_by_hand() {
    // Two steps, a discount of a half and a learning rate of a half. In the first episode:
    // - After its second step, state 0 learns from 1 + 2/2 plus a quarter of the value of state
    //   0, still 0: 2. It moves halfway, to 1.
    // - The third step terminates it. State 1 learns from 2 + 3/2 = 3.5, and moves to 1.75.
    //   Then state 0 learns from the last reward alone, 3, and moves from 1 to 2.
    let n_step = NStepSarsa::new()
        .with_steps(2)
        .with_discount(0.5)
        .with_learning_rate(0.5);
    let table = n_step
        .clone()
        .with_episodes(1)
        .learn(&mut script())
        .unwrap();
    assert_eq!(table.value(&0, &()), 2.0);
    assert_eq!(table.value(&1, &()), 1.75);

    // The second episode is one step, fewer than two: state 0 learns from its reward of 1
    // alone, and moves from 2 to 1.5.
    let table = n_step.with_episodes(2).learn(&mut script()).unwrap();
    assert_eq!(table.value(&0, &()), 1.5);
    assert_eq!(table.value(&1, &()), 1.75);
}

#[test]
fn three_steps_by_hand() {
    // Three steps take in the whole first episode, so nothing is learned until it is over.
    // State 0 then learns from 1 + 2/2 + 3/4 = 2.75 and moves to 1.375, state 1 from 3.5 to
    // 1.75, and state 0 again from 3, moving from 1.375 to 2.1875.
    let n_step = NStepSarsa::new()
        .with_steps(3)
        .with_discount(0.5)
        .with_learning_rate(0.5)
        .with_episodes(1);
    let table = n_step.learn(&mut script()).unwrap();
    assert_eq!(table.value(&0, &()), 2.1875);
    assert_eq!(table.value(&1, &()), 1.75);
}

#[test]
fn a_truncated_episode_learns_from_the_state_it_stopped_in() {
    // A reward of 1 a step for ever is worth 2 with a discount of a half. Two steps, a
    // learning rate of 1, cut off after five steps. The one value starts at 0, and each update
    // reads it as it stands:
    // - after steps 2, 3 and 4: 1 + 1/2 + 1/4 of the value, so 1.5, 1.875, 1.96875;
    // - at the cut, step 4 learns from 1 + 1/2 + 1/4 of 1.96875, 1.9921875, and step 5, the
    //   last, from 1 + 1/2 of that, 1.99609375.
    let n_step = NStepSarsa::new()
        .with_steps(2)
        .with_discount(0.5)
        .with_learning_rate(1.0)
        .with_episodes(1);
    let table = n_step.learn(&mut TimeLimit::new(Endless, 5)).unwrap();
    assert_eq!(table.value(&(), &()), 1.996_093_75);

    // So it comes to 2, whatever the number of steps, as if the episode had gone on.
    for steps in [1, 2, 3, 5, 8] {
        let n_step = NStepSarsa::new()
            .with_steps(steps)
            .with_discount(0.5)
            .with_learning_rate(0.5)
            .with_episodes(100);
        let table = n_step.learn(&mut TimeLimit::new(Endless, 5)).unwrap();
        let value = table.value(&(), &());
        assert!((value - 2.0).abs() < 1e-9, "{steps} steps: {value}");
    }
}

#[test]
fn as_many_steps_as_the_episode_is_every_visit_monte_carlo() {
    // By visits, with every step of every walk in the window, each value is the average of
    // the returns after each visit. Monte Carlo averages them from the last step back, and this
    // from the first forward, so the two agree up to rounding.
    for left_reward in [0.0, -1.0] {
        let walk = || RandomWalk::new().with_left_reward(left_reward);
        let n_step = NStepSarsa::new()
            .with_steps(usize::MAX)
            .with_learning_rate(Schedule::InverseVisits)
            .with_episodes(2_000);
        let monte_carlo = MonteCarlo::new()
            .with_every_visit(true)
            .with_episodes(2_000);
        let ours = n_step.learn(&mut walk()).unwrap();
        let theirs = monte_carlo.learn(&mut walk()).unwrap();
        for state in 1..=5 {
            let (ours, theirs) = (ours.value(&state, &()), theirs.value(&state, &()));
            assert!(
                (ours - theirs).abs() < 1e-12,
                "state {state}: {ours} against {theirs}"
            );
        }
    }
}

/// The root mean square error of the values learned on the 19-state walk, after `episodes`
/// episodes with `steps` steps and a learning rate of `rate`, averaged over `runs` walks.
fn walk_error(steps: usize, rate: f64, episodes: usize, runs: u64) -> f64 {
    let mut total = 0.0;
    for seed in 0..runs {
        let mut walk = RandomWalk::new()
            .with_states(19)
            .with_left_reward(-1.0)
            .with_seed(seed);
        let n_step = NStepSarsa::new()
            .with_steps(steps)
            .with_learning_rate(rate)
            .with_episodes(episodes);
        let table = n_step.learn(&mut walk).unwrap();
        let squares: f64 = (1..=19)
            .map(|state| (table.value(&state, &()) - walk.value(state)).powi(2))
            .sum();
        total += (squares / 19.0).sqrt();
    }
    #[expect(clippy::cast_precision_loss, reason = "a few runs")]
    let runs = runs as f64;
    total / runs
}

#[test]
fn on_the_long_walk_a_few_steps_learn_faster_than_one() {
    // The book's Example 7.1: ten episodes of the 19-state walk, a learning rate of 0.2.
    let errors: Vec<(usize, f64)> = [1, 2, 4, 8, 16]
        .into_iter()
        .map(|steps| (steps, walk_error(steps, 0.2, 10, 100)))
        .collect();
    for (steps, error) in &errors {
        println!("{steps} steps: error {error:.4}");
    }
    let error = |n| errors.iter().find(|(steps, _)| *steps == n).unwrap().1;
    // Down from 0.41 with 1 step to 0.19 with 4, and up again with more.
    assert!(error(4) < error(1), "{errors:?}");
    assert!(error(4) < error(16), "{errors:?}");
}

/// The cells `policy` passes through from the start, the start left out.
fn path(policy: &QTable<Cell, Direction>) -> Vec<Cell> {
    let mut cliff = TimeLimit::new(CliffWalking::new(), 100);
    let mut cell = cliff.reset();
    let mut cells = Vec::new();
    loop {
        let actions = cliff.actions(&cell);
        let step = cliff.step(policy.act(&cell, &actions).unwrap());
        cells.push(step.state);
        if step.end.is_some() {
            return cells;
        }
        cell = step.state;
    }
}

#[test]
fn on_the_cliff_it_keeps_away_from_the_edge() {
    let cliff = || TimeLimit::new(CliffWalking::new(), 100);
    let n_step = NStepSarsa::new().learn(&mut cliff()).unwrap();
    let sarsa = Sarsa::new().learn(&mut cliff()).unwrap();
    for (name, policy) in [("4 steps", n_step), ("sarsa", sarsa)] {
        let cells = path(&policy);
        assert_eq!(cells.last(), Some(&CliffWalking::GOAL), "{name}");
        // Along the top row, as far from the edge as it can be: 17 steps, four more than the
        // shortest way.
        assert_eq!(cells.len(), 17, "{name}");
        assert!(
            cells
                .iter()
                .all(|cell| cell.row < 2 || !(1..=10).contains(&cell.column)),
            "{name}: {cells:?}"
        );
    }
}

#[test]
fn a_taxi_driver_learns_with_a_few_steps_and_is_slower_with_many() {
    // As Gymnasium sets it up: at most 200 steps. `Sarsa`, and so 1 step, gets about 7.9.
    let drive = |steps| {
        let n_step = NStepSarsa::new().with_steps(steps);
        let policy = n_step.learn(&mut TimeLimit::new(Taxi::new(), 200)).unwrap();
        let mut taxi = TimeLimit::new(Taxi::new().with_seed(9), 200);
        let report = evaluate(&policy, &mut taxi, 5_000).unwrap();
        println!("{steps} steps: {report}, {} cut short", report.truncated);
        report
    };
    let four = drive(4);
    assert_eq!(four.truncated, 0, "{four}");
    assert!(four.mean_return > 7.0 && four.mean_return < 8.5, "{four}");

    // With 8, the random actions of the next 8 steps weigh on every value, and after the
    // default 10,000 episodes some passengers are still not delivered.
    let eight = drive(8);
    assert!(eight.truncated > 0, "{eight}");
}

#[test]
fn the_same_seed_gives_the_same_table() {
    let learn = |seed| {
        let mut game = TicTacToe::new();
        let table = NStepSarsa::new()
            .with_episodes(2_000)
            .with_seed(seed)
            .learn(&mut game)
            .unwrap();
        let empty = game.reset();
        (0..9)
            .map(|cell| table.value(&empty, &cell))
            .collect::<Vec<_>>()
    };
    assert_eq!(learn(3), learn(3));
    assert_ne!(learn(3), learn(4));
}

fn invalid(n_step: &NStepSarsa) -> &'static str {
    match n_step.learn(&mut Corridor::new(3)) {
        Err(ReinforcementError::InvalidParameter { name, .. }) => name,
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    let n_step = NStepSarsa::new;
    assert_eq!(invalid(&n_step().with_steps(0)), "steps");
    assert_eq!(invalid(&n_step().with_learning_rate(0.0)), "learning_rate");
    assert_eq!(invalid(&n_step().with_learning_rate(1.5)), "learning_rate");
    assert_eq!(invalid(&n_step().with_discount(-0.1)), "discount");
    assert_eq!(invalid(&n_step().with_discount(1.1)), "discount");
    assert_eq!(invalid(&n_step().with_epsilon(f64::NAN)), "epsilon");
    assert_eq!(
        invalid(&n_step().with_epsilon(Schedule::InverseVisits)),
        "epsilon"
    );
    assert_eq!(
        invalid(&n_step().with_initial_value(f64::INFINITY)),
        "initial_value"
    );
    assert_eq!(invalid(&n_step().with_episodes(0)), "episodes");
    assert!(
        n_step()
            .with_steps(1)
            .with_episodes(1)
            .learn(&mut Corridor::new(3))
            .is_ok()
    );
}

#[test]
fn a_reward_that_is_not_finite_or_a_state_with_no_actions_is_refused() {
    let mut environment = OneStep {
        reward: f64::NAN,
        actions: vec![0],
    };
    assert!(matches!(
        NStepSarsa::new().learn(&mut environment),
        Err(ReinforcementError::NonFiniteReward { .. })
    ));
    let mut environment = OneStep {
        reward: 1.0,
        actions: vec![],
    };
    assert!(matches!(
        NStepSarsa::new().learn(&mut environment),
        Err(ReinforcementError::NoActions)
    ));
}

#[test]
fn it_learns_the_way_out_of_a_corridor() {
    let policy = NStepSarsa::new()
        .with_episodes(500)
        .learn(&mut Corridor::new(6))
        .unwrap();
    for square in 0..5 {
        assert_eq!(
            policy.act(&square, &MOVES),
            Some(&Move::Right),
            "on square {square}"
        );
    }
}

#[test]
fn defaults_match_sarsa_with_four_steps() {
    let defaults = NStepSarsa::new()
        .with_steps(4)
        .with_learning_rate(0.1)
        .with_discount(1.0)
        .with_epsilon(0.1)
        .with_initial_value(0.0)
        .with_episodes(10_000)
        .with_seed(0);
    assert_eq!(NStepSarsa::new(), defaults);
    assert_eq!(NStepSarsa::default(), defaults);
}
