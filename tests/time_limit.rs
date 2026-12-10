//! How `TimeLimit` cuts episodes short, and what is learned from a step that was cut short.

mod common;

use common::{Corridor, Endless, First, MOVES, Move};
use reinforcement::environments::TimeLimit;
use reinforcement::{End, Environment, ExpectedSarsa, Learn, QLearning, Sarsa, evaluate};

#[test]
fn the_step_that_reaches_the_limit_is_truncated() {
    let mut endless = TimeLimit::new(Endless, 3);
    endless.reset();
    assert_eq!(endless.step(&()).end, None);
    assert_eq!(endless.step(&()).end, None);
    assert_eq!(endless.step(&()).end, Some(End::Truncated));
}

#[test]
fn a_reset_starts_the_count_again() {
    let mut endless = TimeLimit::new(Endless, 2);
    for _ in 0..3 {
        endless.reset();
        assert_eq!(endless.step(&()).end, None);
        assert_eq!(endless.step(&()).end, Some(End::Truncated));
    }
}

#[test]
fn an_ending_within_the_limit_is_passed_on() {
    // Two steps to the exit, and room for five.
    let mut corridor = TimeLimit::new(Corridor::new(3), 5);
    corridor.reset();
    assert_eq!(corridor.step(&Move::Right).end, None);
    assert_eq!(corridor.step(&Move::Right).end, Some(End::Terminated));
}

#[test]
fn an_ending_on_the_last_step_allowed_stays_an_ending() {
    let mut corridor = TimeLimit::new(Corridor::new(3), 2);
    corridor.reset();
    corridor.step(&Move::Right);
    assert_eq!(corridor.step(&Move::Right).end, Some(End::Terminated));
}

#[test]
fn the_actions_are_those_of_the_environment() {
    let corridor = TimeLimit::new(Corridor::new(3), 2);
    assert_eq!(corridor.actions(&0), MOVES.to_vec());
}

#[test]
fn the_environment_comes_back_out() {
    let corridor = TimeLimit::new(Corridor::new(7), 2).into_inner();
    assert_eq!(corridor.length, 7);
}

#[test]
#[should_panic(expected = "at least one step")]
fn a_limit_of_no_steps_panics() {
    let _ = TimeLimit::new(Endless, 0);
}

#[test]
fn evaluate_counts_the_episodes_cut_short() {
    let report = evaluate(&First, &mut TimeLimit::new(Endless, 4), 10).unwrap();
    assert_eq!(report.mean_return, 4.0);
    assert_eq!(report.truncated, 10);

    // Going left never reaches the exit. Going nowhere costs 1 a step.
    let report = evaluate(&First, &mut TimeLimit::new(Corridor::new(3), 6), 5).unwrap();
    assert_eq!(report.mean_return, -6.0);
    assert_eq!(report.truncated, 5);
}

#[test]
fn evaluate_counts_none_where_every_episode_ends() {
    let mut environment = common::OneStep {
        reward: 1.0,
        actions: vec![0],
    };
    assert_eq!(evaluate(&First, &mut environment, 5).unwrap().truncated, 0);
}

#[test]
fn a_step_cut_short_is_learned_from_as_if_the_episode_went_on() {
    // A reward of 1 for ever, each worth half the one before, comes to 2. Were the cut-off
    // taken for an ending, the value would settle well below that, at 5/3.
    let value = |table: &reinforcement::QTable<(), ()>| table.value(&(), &());
    let limited = || TimeLimit::new(Endless, 5);

    let sarsa = Sarsa::new().with_discount(0.5).with_episodes(200);
    let q_learning = QLearning::new().with_discount(0.5).with_episodes(200);
    let expected = ExpectedSarsa::new().with_discount(0.5).with_episodes(200);
    for (name, learned) in [
        ("sarsa", value(&sarsa.learn(&mut limited()).unwrap())),
        (
            "q-learning",
            value(&q_learning.learn(&mut limited()).unwrap()),
        ),
        (
            "expected sarsa",
            value(&expected.learn(&mut limited()).unwrap()),
        ),
    ] {
        assert!((learned - 2.0).abs() < 1e-6, "{name} {learned}");
    }
}

#[test]
fn the_limit_does_not_change_what_a_corridor_is_worth() {
    // Long enough to get out most of the time, short enough to cut some episodes off.
    let limited = QLearning::new()
        .with_learning_rate(1.0)
        .with_episodes(300)
        .learn(&mut TimeLimit::new(Corridor::new(4), 6))
        .unwrap();
    assert_eq!(limited.value(&0, &Move::Right), -3.0);
    assert_eq!(limited.value(&1, &Move::Left), -4.0);
}
