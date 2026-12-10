//! What `Sarsa` checks, learns and returns.

mod common;

use common::{Corridor, MOVES, Move, OneStep};
use reinforcement::environments::TicTacToe;
use reinforcement::{Environment, Learn, Policy, ReinforcementError, Sarsa};

fn invalid(sarsa: &Sarsa) -> &'static str {
    match sarsa.learn(&mut Corridor::new(3)) {
        Err(ReinforcementError::InvalidParameter { name, .. }) => name,
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    assert_eq!(
        invalid(&Sarsa::new().with_learning_rate(0.0)),
        "learning_rate"
    );
    assert_eq!(
        invalid(&Sarsa::new().with_learning_rate(1.5)),
        "learning_rate"
    );
    assert_eq!(
        invalid(&Sarsa::new().with_learning_rate(f64::NAN)),
        "learning_rate"
    );
    assert_eq!(invalid(&Sarsa::new().with_discount(-0.1)), "discount");
    assert_eq!(invalid(&Sarsa::new().with_discount(1.1)), "discount");
    assert_eq!(invalid(&Sarsa::new().with_epsilon(-0.1)), "epsilon");
    assert_eq!(invalid(&Sarsa::new().with_epsilon(f64::NAN)), "epsilon");
    assert_eq!(invalid(&Sarsa::new().with_episodes(0)), "episodes");
}

#[test]
fn the_ends_of_each_range_are_accepted() {
    let sarsa = Sarsa::new().with_episodes(1);
    let mut corridor = Corridor::new(3);
    assert!(
        sarsa
            .clone()
            .with_learning_rate(1.0)
            .learn(&mut corridor)
            .is_ok()
    );
    assert!(
        sarsa
            .clone()
            .with_discount(0.0)
            .learn(&mut corridor)
            .is_ok()
    );
    assert!(sarsa.clone().with_epsilon(0.0).learn(&mut corridor).is_ok());
    assert!(sarsa.with_epsilon(1.0).learn(&mut corridor).is_ok());
}

#[test]
fn it_learns_the_way_out_of_a_corridor() {
    let policy = Sarsa::new()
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
fn values_are_the_reward_still_to_come() {
    // Never a random action and a learning rate of 1: after enough episodes each value is exact.
    let sarsa = Sarsa::new()
        .with_epsilon(0.0)
        .with_learning_rate(1.0)
        .with_episodes(200);
    let table = sarsa.learn(&mut Corridor::new(4)).unwrap();
    // From square 2 the exit is one step away, from square 0 three.
    assert_eq!(table.value(&2, &Move::Right), -1.0);
    assert_eq!(table.value(&1, &Move::Right), -2.0);
    assert_eq!(table.value(&0, &Move::Right), -3.0);
}

#[test]
fn a_discount_makes_later_rewards_count_for_less() {
    let sarsa = Sarsa::new()
        .with_epsilon(0.0)
        .with_learning_rate(1.0)
        .with_discount(0.5)
        .with_episodes(200);
    let table = sarsa.learn(&mut Corridor::new(4)).unwrap();
    assert_eq!(table.value(&2, &Move::Right), -1.0);
    assert_eq!(table.value(&1, &Move::Right), -1.5);
    assert_eq!(table.value(&0, &Move::Right), -1.75);
}

#[test]
fn what_was_never_tried_is_worth_nothing() {
    let table = Sarsa::new()
        .with_episodes(10)
        .learn(&mut Corridor::new(3))
        .unwrap();
    assert_eq!(table.value(&200, &Move::Left), 0.0);
    // The exit is never acted in, so only squares 0 and 1 are in the table.
    assert_eq!(table.n_states(), 2);
}

#[test]
fn a_state_never_met_gets_the_action_listed_first() {
    let table = Sarsa::new()
        .with_episodes(10)
        .learn(&mut Corridor::new(3))
        .unwrap();
    assert_eq!(
        table.act(&200, &[Move::Right, Move::Left]),
        Some(&Move::Right)
    );
    assert_eq!(table.act(&200, &[]), None);
}

#[test]
fn the_same_seed_gives_the_same_table() {
    let learn = |seed| {
        let mut game = TicTacToe::new();
        let table = Sarsa::new()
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
fn a_reward_that_is_not_finite_is_refused() {
    for reward in [f64::NAN, f64::INFINITY] {
        let mut environment = OneStep {
            reward,
            actions: vec![0],
        };
        assert!(matches!(
            Sarsa::new().learn(&mut environment),
            Err(ReinforcementError::NonFiniteReward { .. })
        ));
    }
}

#[test]
fn a_state_with_no_actions_is_refused() {
    let mut environment = OneStep {
        reward: 1.0,
        actions: vec![],
    };
    assert!(matches!(
        Sarsa::new().learn(&mut environment),
        Err(ReinforcementError::NoActions)
    ));
}

#[test]
fn one_step_episodes_learn_the_reward() {
    let mut environment = OneStep {
        reward: 2.0,
        actions: vec![7],
    };
    let table = Sarsa::new()
        .with_learning_rate(1.0)
        .with_episodes(1)
        .learn(&mut environment)
        .unwrap();
    assert_eq!(table.value(&(), &7), 2.0);
}
