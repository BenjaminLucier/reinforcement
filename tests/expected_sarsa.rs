//! What `ExpectedSarsa` checks and learns, next to `Sarsa` and `QLearning`.

mod common;

use common::{Corridor, First, MOVES, Move, OneStep};
use reinforcement::environments::TicTacToe;
use reinforcement::{
    Environment, ExpectedSarsa, Learn, Policy, QLearning, ReinforcementError, Sarsa, evaluate,
};

fn invalid(learner: &ExpectedSarsa) -> &'static str {
    match learner.learn(&mut Corridor::new(3)) {
        Err(ReinforcementError::InvalidParameter { name, .. }) => name,
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    assert_eq!(
        invalid(&ExpectedSarsa::new().with_learning_rate(0.0)),
        "learning_rate"
    );
    assert_eq!(
        invalid(&ExpectedSarsa::new().with_learning_rate(f64::NAN)),
        "learning_rate"
    );
    assert_eq!(
        invalid(&ExpectedSarsa::new().with_discount(1.1)),
        "discount"
    );
    assert_eq!(invalid(&ExpectedSarsa::new().with_epsilon(-0.1)), "epsilon");
    assert_eq!(invalid(&ExpectedSarsa::new().with_episodes(0)), "episodes");
}

#[test]
fn it_learns_the_way_out_of_a_corridor() {
    let policy = ExpectedSarsa::new()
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
fn with_no_random_actions_it_is_q_learning() {
    let empty = TicTacToe::new().reset();
    let expected = ExpectedSarsa::new()
        .with_epsilon(0.0)
        .with_episodes(2_000)
        .learn(&mut TicTacToe::new())
        .unwrap();
    let best = QLearning::new()
        .with_epsilon(0.0)
        .with_episodes(2_000)
        .learn(&mut TicTacToe::new())
        .unwrap();
    assert_eq!(expected.n_states(), best.n_states());
    for cell in 0..9 {
        assert_eq!(expected.value(&empty, &cell), best.value(&empty, &cell));
    }
}

#[test]
fn its_values_are_those_of_the_way_it_acts_random_moves_included() {
    // With half the moves random it steps towards the exit three times in four. Working that
    // out by hand, the first step towards the exit is worth -127/27.
    let table = ExpectedSarsa::new()
        .with_epsilon(0.5)
        .with_episodes(5_000)
        .learn(&mut Corridor::new(4))
        .unwrap();
    let value = table.value(&0, &Move::Right);
    println!("expected sarsa {value:.3}");
    assert!(
        (value + 127.0 / 27.0).abs() < 0.05,
        "expected sarsa {value}"
    );
}

#[test]
fn its_values_depend_less_on_luck_than_sarsa_s() {
    // The corridor has no luck of its own, so with a learning rate of 1 the only noise left
    // is which action comes next. SARSA learns from that one action, and this from all.
    let spread = |value: &dyn Fn(u64) -> f64| {
        let values: Vec<f64> = (0..20).map(value).collect();
        let highest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
        println!("mean {:.3}", values.iter().sum::<f64>() / 20.0);
        highest - lowest
    };
    let averaged = spread(&|seed| {
        ExpectedSarsa::new()
            .with_epsilon(0.5)
            .with_learning_rate(1.0)
            .with_episodes(500)
            .with_seed(seed)
            .learn(&mut Corridor::new(4))
            .unwrap()
            .value(&0, &Move::Right)
    });
    let followed = spread(&|seed| {
        Sarsa::new()
            .with_epsilon(0.5)
            .with_learning_rate(1.0)
            .with_episodes(500)
            .with_seed(seed)
            .learn(&mut Corridor::new(4))
            .unwrap()
            .value(&0, &Move::Right)
    });
    println!("spread: expected sarsa {averaged:.3}, sarsa {followed:.3}");
    assert!(averaged < 1e-9, "expected sarsa {averaged}");
    assert!(followed > 1.0, "sarsa {followed}");
}

#[test]
fn the_same_seed_gives_the_same_table() {
    let learn = |seed| {
        let mut game = TicTacToe::new();
        let learner = ExpectedSarsa::new().with_episodes(2_000).with_seed(seed);
        let table = learner.learn(&mut game).unwrap();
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
    let mut environment = OneStep {
        reward: f64::NAN,
        actions: vec![0],
    };
    assert!(matches!(
        ExpectedSarsa::new().learn(&mut environment),
        Err(ReinforcementError::NonFiniteReward { .. })
    ));
}

#[test]
fn a_state_with_no_actions_is_refused() {
    let mut environment = OneStep {
        reward: 1.0,
        actions: vec![],
    };
    assert!(matches!(
        ExpectedSarsa::new().learn(&mut environment),
        Err(ReinforcementError::NoActions)
    ));
}

#[test]
fn it_learns_to_beat_a_random_opponent() {
    let mut game = TicTacToe::new();
    let policy = ExpectedSarsa::new()
        .with_episodes(50_000)
        .learn(&mut game)
        .unwrap();

    let learned = evaluate(&policy, &mut game, 2_000).unwrap().mean_return;
    let baseline = evaluate(&First, &mut game, 2_000).unwrap().mean_return;
    println!("learned {learned:.3}, baseline {baseline:.3}");
    assert!(learned > 0.9, "mean return {learned}");
    assert!(
        learned > baseline + 0.2,
        "learned {learned}, baseline {baseline}"
    );
}
