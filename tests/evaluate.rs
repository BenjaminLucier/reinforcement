//! How `evaluate` plays a policy and what it reports.

mod common;

use common::{Corridor, First, Move, OneStep};
use reinforcement::{Policy, ReinforcementError, evaluate};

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
    assert_eq!(report.to_string(), "mean return -4.000 over 3 episodes");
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
