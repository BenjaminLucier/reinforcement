//! What `MonteCarlo` checks, learns and returns.

mod common;

use common::{Corridor, Endless, MOVES, Move, OneStep};
use reinforcement::environments::{
    Blackjack, Cell, CliffWalking, Direction, Hand, Play, RandomWalk, Taxi, TicTacToe, TimeLimit,
};
use reinforcement::{
    End, Environment, Learn, MonteCarlo, Policy, QTable, ReinforcementError, Sarsa, Schedule, Step,
    evaluate,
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

/// From state 0 to 1 and back to 0, then out: rewards 1, 2 and 3. With a discount of a half,
/// the returns after each step are 2.75, 3.5 and 3. Then straight out from 0, for 1.
fn script() -> Script {
    Script::new(vec![vec![(1, 1.0), (0, 2.0), (9, 3.0)], vec![(9, 1.0)]])
}

fn learn(monte_carlo: MonteCarlo, episodes: usize) -> QTable<u8, ()> {
    let monte_carlo = monte_carlo.with_discount(0.5).with_episodes(episodes);
    monte_carlo.learn(&mut script()).unwrap()
}

#[test]
fn first_visit_learns_from_the_return_after_the_first_time_only() {
    let table = learn(MonteCarlo::new(), 1);
    assert_eq!(table.value(&0, &()), 2.75);
    assert_eq!(table.value(&1, &()), 3.5);
    // The second episode's return of 1 is averaged in.
    let table = learn(MonteCarlo::new(), 2);
    assert_eq!(table.value(&0, &()), 1.875);
    assert_eq!(table.value(&1, &()), 3.5);
}

#[test]
fn every_visit_averages_the_return_after_each_time() {
    let every = MonteCarlo::new().with_every_visit(true);
    let table = learn(every.clone(), 1);
    // The average of 2.75 and 3.
    assert_eq!(table.value(&0, &()), 2.875);
    assert_eq!(table.value(&1, &()), 3.5);
    // The average of 2.75, 3 and 1.
    let table = learn(every, 2);
    assert_eq!(table.value(&0, &()), 2.25);
    assert_eq!(table.value(&1, &()), 3.5);
}

#[test]
fn a_constant_learning_rate_moves_part_of_the_way() {
    let table = learn(MonteCarlo::new().with_learning_rate(0.5), 2);
    // Halfway from 0 to 2.75, then halfway from 1.375 to 1.
    assert_eq!(table.value(&0, &()), 1.1875);
    assert_eq!(table.value(&1, &()), 1.75);
}

#[test]
fn a_truncated_episode_is_learned_from_as_far_as_it_went() {
    // A reward of 1 a step for ever is worth 2 with a discount of a half. Cut off after five
    // steps, the return from the first is 1 + 1/2 + 1/4 + 1/8 + 1/16.
    let monte_carlo = MonteCarlo::new().with_discount(0.5).with_episodes(3);
    let table = monte_carlo.learn(&mut TimeLimit::new(Endless, 5)).unwrap();
    assert_eq!(table.value(&(), &()), 1.9375);

    // Every visit averages the returns after each of the five steps, the last only 1.
    let every = monte_carlo.with_every_visit(true);
    let table = every.learn(&mut TimeLimit::new(Endless, 5)).unwrap();
    let mean = (1.9375 + 1.875 + 1.75 + 1.5 + 1.0) / 5.0;
    assert!((table.value(&(), &()) - mean).abs() < 1e-12);
}

#[test]
fn defaults_match_the_other_learners_but_the_learning_rate() {
    let defaults = MonteCarlo::new()
        .with_learning_rate(Schedule::InverseVisits)
        .with_discount(1.0)
        .with_epsilon(0.1)
        .with_initial_value(0.0)
        .with_episodes(10_000)
        .with_seed(0)
        .with_every_visit(false);
    assert_eq!(MonteCarlo::new(), defaults);
    assert_eq!(MonteCarlo::default(), defaults);
}

fn invalid(monte_carlo: &MonteCarlo) -> &'static str {
    match monte_carlo.learn(&mut Corridor::new(3)) {
        Err(ReinforcementError::InvalidParameter { name, .. }) => name,
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    let monte_carlo = MonteCarlo::new;
    assert_eq!(
        invalid(&monte_carlo().with_learning_rate(0.0)),
        "learning_rate"
    );
    assert_eq!(
        invalid(&monte_carlo().with_learning_rate(1.5)),
        "learning_rate"
    );
    assert_eq!(invalid(&monte_carlo().with_discount(-0.1)), "discount");
    assert_eq!(invalid(&monte_carlo().with_discount(1.1)), "discount");
    assert_eq!(invalid(&monte_carlo().with_epsilon(f64::NAN)), "epsilon");
    assert_eq!(
        invalid(&monte_carlo().with_epsilon(Schedule::InverseVisits)),
        "epsilon"
    );
    assert_eq!(
        invalid(&monte_carlo().with_initial_value(f64::INFINITY)),
        "initial_value"
    );
    assert_eq!(invalid(&monte_carlo().with_episodes(0)), "episodes");
}

#[test]
fn a_reward_that_is_not_finite_or_a_state_with_no_actions_is_refused() {
    let mut environment = OneStep {
        reward: f64::NAN,
        actions: vec![0],
    };
    assert!(matches!(
        MonteCarlo::new().learn(&mut environment),
        Err(ReinforcementError::NonFiniteReward { .. })
    ));
    let mut environment = OneStep {
        reward: 1.0,
        actions: vec![],
    };
    assert!(matches!(
        MonteCarlo::new().learn(&mut environment),
        Err(ReinforcementError::NoActions)
    ));
}

#[test]
fn it_learns_the_way_out_of_a_corridor() {
    let policy = MonteCarlo::new()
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
fn the_same_seed_gives_the_same_table() {
    let learn = |seed| {
        let mut game = TicTacToe::new();
        let table = MonteCarlo::new()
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

#[test]
fn the_values_of_the_random_walk_come_close_to_the_true_ones() {
    let truth = RandomWalk::new();
    for every_visit in [false, true] {
        let monte_carlo = MonteCarlo::new().with_every_visit(every_visit);
        let table = monte_carlo.learn(&mut RandomWalk::new()).unwrap();
        for state in 1..=5 {
            let (learned, real) = (table.value(&state, &()), truth.value(state));
            println!("every visit {every_visit}, state {state}: {learned:.4} against {real:.4}");
            assert!(
                (learned - real).abs() < 0.02,
                "every visit {every_visit}, state {state}: {learned}"
            );
        }
    }
}

/// Sticks on `self.0` or more, and hits below it.
struct StickFrom(u8);

impl Policy<Hand, Play> for StickFrom {
    fn act<'a>(&self, hand: &Hand, plays: &'a [Play]) -> Option<&'a Play> {
        let play = if hand.total >= self.0 {
            Play::Stick
        } else {
            Play::Hit
        };
        plays.iter().find(|&&listed| listed == play)
    }
}

/// The mean return of `policy` over 200,000 hands.
fn play(policy: &impl Policy<Hand, Play>) -> f64 {
    let mut table = Blackjack::new().with_seed(9);
    evaluate(policy, &mut table, 200_000).unwrap().mean_return
}

#[test]
fn blackjack_is_learned_better_than_any_fixed_total_to_stick_on() {
    let table = MonteCarlo::new()
        .with_episodes(300_000)
        .learn(&mut Blackjack::new())
        .unwrap();
    let fixed = (12..=20)
        .map(|total| play(&StickFrom(total)))
        .fold(f64::NEG_INFINITY, f64::max);
    let learned = play(&table);
    println!("monte carlo {learned:.4}, best fixed total {fixed:.4}");
    assert!(learned > fixed + 0.01, "{learned} against {fixed}");
    assert!(learned > -0.06 && learned < -0.03, "{learned}");
    for dealer in 1..=10 {
        let hand = |total| Hand {
            total,
            dealer,
            usable_ace: false,
        };
        let plays = [Play::Hit, Play::Stick];
        assert_eq!(table.act(&hand(20), &plays), Some(&Play::Stick));
        assert_eq!(table.act(&hand(11), &plays), Some(&Play::Hit));
    }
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
fn on_the_cliff_it_finds_a_way_that_wanders() {
    let monte_carlo = MonteCarlo::new()
        .learn(&mut TimeLimit::new(CliffWalking::new(), 100))
        .unwrap();
    let sarsa = Sarsa::new()
        .learn(&mut TimeLimit::new(CliffWalking::new(), 100))
        .unwrap();
    let (ours, theirs) = (path(&monte_carlo), path(&sarsa));
    assert_eq!(ours.last(), Some(&CliffWalking::GOAL));
    // Both take 17 steps under the same limit: Sarsa along the top row, this a way that wanders
    // back down to the row by the edge before it is past the cliff.
    assert_eq!((ours.len(), theirs.len()), (17, 17));
    let by_the_edge = |cells: &[Cell]| {
        cells
            .iter()
            .any(|cell| cell.row == 2 && (1..=10).contains(&cell.column))
    };
    assert!(by_the_edge(&ours), "{ours:?}");
    assert!(!by_the_edge(&theirs), "{theirs:?}");

    // Every visit learns a way that goes round in a loop.
    let every = MonteCarlo::new()
        .with_every_visit(true)
        .learn(&mut TimeLimit::new(CliffWalking::new(), 100))
        .unwrap();
    assert_eq!(path(&every).len(), 100);
}

#[test]
fn a_taxi_driver_takes_many_more_episodes_than_with_sarsa() {
    for (episodes, low, high) in [(10_000, -100.0, -60.0), (50_000, -20.0, 0.0)] {
        let monte_carlo = MonteCarlo::new().with_episodes(episodes);
        let policy = monte_carlo
            .learn(&mut TimeLimit::new(Taxi::new(), 200))
            .unwrap();
        let mut taxi = TimeLimit::new(Taxi::new().with_seed(9), 200);
        let report = evaluate(&policy, &mut taxi, 5_000).unwrap();
        println!(
            "{episodes} episodes: {report}, {} cut short",
            report.truncated
        );
        assert!(report.truncated > 0, "{report}");
        assert!(
            report.mean_return > low && report.mean_return < high,
            "{report}"
        );
    }
}
