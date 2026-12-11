//! How `evaluate` plays a policy and what it reports.

mod common;

use common::{Corridor, Endless, First, Move, OneStep, Scripted};
use reinforcement::environments::{FrozenLake, Recorder, TimeLimit};
use reinforcement::{End, Evaluator, Plan, Policy, ReinforcementError, ValueIteration, evaluate};

/// Always goes right.
struct Right;

impl Policy<u8, Move> for Right {
    fn act<'a>(&self, _state: &u8, actions: &'a [Move]) -> Option<&'a Move> {
        actions.iter().find(|&&action| action == Move::Right)
    }
}

#[test]
fn the_return_is_the_rewards_of_an_episode_added_up() {
    // Four steps to the exit, each costing 1.
    let report = evaluate(&Right, &mut Corridor::new(5), 3).unwrap();
    assert_eq!(report.episodes, 3);
    assert_eq!(report.mean_return, -4.0);
    assert_eq!(
        report.to_string(),
        "mean return -4.000 ± 0.000 over 3 episodes, from -4.000 to -4.000, 4.0 steps on average"
    );
}

#[test]
fn a_policy_and_environment_with_no_luck_have_no_spread() {
    let report = evaluate(&Right, &mut Corridor::new(5), 7).unwrap();
    assert_eq!(report.standard_deviation, 0.0);
    assert_eq!(report.standard_error, 0.0);
    assert_eq!((report.lowest_return, report.highest_return), (-4.0, -4.0));
    assert_eq!(report.mean_length, 4.0);
}

#[test]
fn the_spread_range_and_length_are_those_of_the_returns() {
    // Returns 1, 2, 3 and 6, from 1, 2, 3 and 6 steps. The mean is 3, and the squared
    // distances from it come to 4 + 1 + 0 + 9 = 14, over 3 for the sample variance.
    let episodes = [1, 2, 3, 6].map(|steps| vec![1.0; steps]).to_vec();
    let report = evaluate(&First, &mut Scripted::new(episodes), 4).unwrap();
    assert_eq!(report.mean_return, 3.0);
    let deviation = (14.0_f64 / 3.0).sqrt();
    assert!(
        (report.standard_deviation - deviation).abs() < 1e-12,
        "{report:?}"
    );
    assert!(
        (report.standard_error - deviation / 2.0).abs() < 1e-12,
        "{report:?}"
    );
    assert_eq!((report.lowest_return, report.highest_return), (1.0, 6.0));
    assert_eq!(report.mean_length, 3.0);
    assert_eq!(report.truncated, 0);
}

#[test]
fn the_spread_stays_exact_for_large_returns_close_together() {
    // Squaring returns of a billion would lose the 1, 2 and 3 a sum of squares needs.
    let episodes = vec![vec![1e9 + 1.0], vec![1e9 + 2.0], vec![1e9 + 3.0]];
    let report = evaluate(&First, &mut Scripted::new(episodes), 3).unwrap();
    assert_eq!(report.mean_return, 1e9 + 2.0);
    assert_eq!(report.standard_deviation, 1.0);
}

#[test]
fn one_episode_has_no_spread() {
    let episodes = vec![vec![2.0, -0.5]];
    let report = evaluate(&First, &mut Scripted::new(episodes), 1).unwrap();
    assert_eq!(report.episodes, 1);
    assert_eq!(report.mean_return, 1.5);
    assert_eq!(report.standard_deviation, 0.0);
    assert_eq!(report.standard_error, 0.0);
    assert_eq!((report.lowest_return, report.highest_return), (1.5, 1.5));
    assert_eq!(report.mean_length, 2.0);
}

#[test]
fn the_report_agrees_with_the_episodes_worked_out_directly() {
    // The best way across slippery ice, from a fixed seed: some crossings reach the goal, some
    // fall in or run out of time, at lengths that vary.
    let policy = ValueIteration::new().plan(&FrozenLake::new()).unwrap();
    let mut lake = Recorder::new(TimeLimit::new(FrozenLake::new().with_seed(3), 30));
    let report = evaluate(&policy, &mut lake, 500).unwrap();
    let episodes = lake.episodes();
    assert_eq!(episodes.len(), 500);

    let count = 500.0;
    let returns: Vec<f64> = episodes.iter().map(|episode| episode.total).collect();
    let mean = returns.iter().sum::<f64>() / count;
    let variance = returns.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / (count - 1.0);
    let lengths = episodes.iter().map(|episode| episode.length).sum::<usize>();

    println!("{report}");
    assert!(report.lowest_return < report.highest_return, "{report}");
    assert!(report.truncated > 0, "{report}");
    assert!((report.mean_return - mean).abs() < 1e-12);
    assert!((report.standard_deviation - variance.sqrt()).abs() < 1e-12);
    assert!((report.standard_error - (variance / count).sqrt()).abs() < 1e-12);
    let lowest = returns.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(
        (report.lowest_return, report.highest_return),
        (lowest, highest)
    );
    assert_eq!(
        report.mean_length,
        f64::from(u32::try_from(lengths).unwrap()) / count
    );
    let truncated = episodes
        .iter()
        .filter(|episode| episode.end == Some(End::Truncated));
    assert_eq!(report.truncated, truncated.count());
}

#[test]
fn the_report_names_the_episodes_truncated_when_there_are_any() {
    let report = evaluate(&First, &mut TimeLimit::new(Endless, 4), 10).unwrap();
    assert_eq!(
        report.to_string(),
        "mean return 4.000 ± 0.000 over 10 episodes, from 4.000 to 4.000, 4.0 steps on average, \
         10 truncated"
    );
}

#[test]
fn the_report_of_one_episode_says_episode() {
    let report = evaluate(&Right, &mut Corridor::new(5), 1).unwrap();
    assert_eq!(
        report.to_string(),
        "mean return -4.000 ± 0.000 over 1 episode, from -4.000 to -4.000, 4.0 steps on average"
    );
}

#[test]
fn a_policy_that_loops_is_cut_short_at_the_default_cap() {
    // Going left never reaches the exit, so with no cap this would never return.
    let report = evaluate(&First, &mut Corridor::new(3), 4).unwrap();
    assert_eq!(report.truncated, 4);
    assert_eq!(report.mean_length, 10_000.0);
    assert_eq!(report.mean_return, -10_000.0);
    assert_eq!(Evaluator::new(), Evaluator::default());
    assert_eq!(Evaluator::new(), Evaluator::new().with_max_steps(10_000));
}

#[test]
fn the_cap_can_be_changed() {
    let report = Evaluator::new()
        .with_max_steps(7)
        .evaluate(&First, &mut Endless, 3)
        .unwrap();
    assert_eq!(report.episodes, 3);
    assert_eq!(report.truncated, 3);
    assert_eq!(report.mean_return, 7.0);
    assert_eq!(report.mean_length, 7.0);
}

#[test]
fn only_the_episodes_that_reach_the_cap_are_cut_short() {
    // One step, then five: the second is cut short at three.
    let episodes = vec![vec![1.0], vec![1.0; 5]];
    let report = Evaluator::new()
        .with_max_steps(3)
        .evaluate(&First, &mut Scripted::new(episodes), 2)
        .unwrap();
    assert_eq!(report.truncated, 1);
    assert_eq!((report.lowest_return, report.highest_return), (1.0, 3.0));
    assert_eq!(report.mean_length, 2.0);
}

#[test]
fn an_ending_on_the_last_step_allowed_stays_an_ending() {
    // Two steps to the exit, and a cap of two.
    let report = Evaluator::new()
        .with_max_steps(2)
        .evaluate(&Right, &mut Corridor::new(3), 5)
        .unwrap();
    assert_eq!(report.truncated, 0);
    assert_eq!(report.mean_return, -2.0);
}

#[test]
fn a_time_limit_and_the_cap_on_the_same_step_count_once() {
    let report = Evaluator::new()
        .with_max_steps(4)
        .evaluate(&First, &mut TimeLimit::new(Endless, 4), 10)
        .unwrap();
    assert_eq!(report.truncated, 10);
    assert_eq!(report.mean_length, 4.0);
}

#[test]
fn a_cap_of_no_steps_is_refused() {
    assert!(matches!(
        Evaluator::new()
            .with_max_steps(0)
            .evaluate(&Right, &mut Corridor::new(5), 1),
        Err(ReinforcementError::InvalidParameter {
            name: "max_steps",
            ..
        })
    ));
}

#[test]
fn no_episodes_is_refused() {
    assert!(matches!(
        evaluate(&Right, &mut Corridor::new(5), 0),
        Err(ReinforcementError::InvalidParameter {
            name: "episodes",
            ..
        })
    ));
}

#[test]
fn a_state_with_no_actions_is_refused() {
    let mut environment = OneStep {
        reward: 1.0,
        actions: vec![],
    };
    assert!(matches!(
        evaluate(&First, &mut environment, 1),
        Err(ReinforcementError::NoActions)
    ));
}

#[test]
fn a_reward_that_is_not_finite_is_refused() {
    let mut environment = OneStep {
        reward: f64::NAN,
        actions: vec![0],
    };
    assert!(matches!(
        evaluate(&First, &mut environment, 1),
        Err(ReinforcementError::NonFiniteReward { .. })
    ));
}
