//! What `QLearning` checks and learns, and how it differs from `Sarsa`.

mod common;

use common::{Corridor, First, MOVES, Move, OneStep};
use reinforcement::environments::TicTacToe;
use reinforcement::{Environment, Learn, Policy, QLearning, ReinforcementError, Sarsa, evaluate};

fn invalid(q_learning: &QLearning) -> &'static str {
    match q_learning.learn(&mut Corridor::new(3)) {
        Err(ReinforcementError::InvalidParameter { name, .. }) => name,
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    assert_eq!(
        invalid(&QLearning::new().with_learning_rate(0.0)),
        "learning_rate"
    );
    assert_eq!(
        invalid(&QLearning::new().with_learning_rate(f64::NAN)),
        "learning_rate"
    );
    assert_eq!(invalid(&QLearning::new().with_discount(1.1)), "discount");
    assert_eq!(invalid(&QLearning::new().with_epsilon(-0.1)), "epsilon");
    assert_eq!(invalid(&QLearning::new().with_episodes(0)), "episodes");
}

#[test]
fn it_learns_the_way_out_of_a_corridor() {
    let policy = QLearning::new()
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
fn a_discount_makes_later_rewards_count_for_less() {
    let q_learning = QLearning::new()
        .with_learning_rate(1.0)
        .with_discount(0.5)
        .with_episodes(200);
    let table = q_learning.learn(&mut Corridor::new(4)).unwrap();
    assert_eq!(table.value(&2, &Move::Right), -1.0);
    assert_eq!(table.value(&1, &Move::Right), -1.5);
    assert_eq!(table.value(&0, &Move::Right), -1.75);
}

#[test]
fn its_values_are_those_of_the_best_way_however_much_it_explores() {
    // Half its moves are random, and it still learns what the shortest way out costs.
    let explore = |epsilon| {
        QLearning::new()
            .with_epsilon(epsilon)
            .with_learning_rate(1.0)
    };
    for epsilon in [0.1, 0.5, 1.0] {
        let table = explore(epsilon)
            .with_episodes(300)
            .learn(&mut Corridor::new(4))
            .unwrap();
        assert_eq!(table.value(&0, &Move::Right), -3.0, "epsilon {epsilon}");
        assert_eq!(table.value(&1, &Move::Left), -4.0, "epsilon {epsilon}");
    }
}

#[test]
fn sarsa_counts_the_cost_of_its_random_moves_and_q_learning_does_not() {
    let mut corridor = Corridor::new(4);
    let q_learning = QLearning::new().with_epsilon(0.5).with_episodes(5_000);
    let sarsa = Sarsa::new().with_epsilon(0.5).with_episodes(5_000);
    let best = q_learning
        .learn(&mut corridor)
        .unwrap()
        .value(&0, &Move::Right);
    let followed = sarsa.learn(&mut corridor).unwrap().value(&0, &Move::Right);
    println!("q-learning {best:.3}, sarsa {followed:.3}");
    assert!((best + 3.0).abs() < 0.01, "q-learning {best}");
    assert!(followed < -3.5, "sarsa {followed}");
}

#[test]
fn the_same_seed_gives_the_same_table() {
    let learn = |seed| {
        let mut game = TicTacToe::new();
        let q_learning = QLearning::new().with_episodes(2_000).with_seed(seed);
        let table = q_learning.learn(&mut game).unwrap();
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
        QLearning::new().learn(&mut environment),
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
        QLearning::new().learn(&mut environment),
        Err(ReinforcementError::NoActions)
    ));
}

#[test]
fn it_learns_to_beat_a_random_opponent() {
    let mut game = TicTacToe::new();
    let policy = QLearning::new()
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
