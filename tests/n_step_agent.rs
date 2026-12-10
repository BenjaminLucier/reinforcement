//! What the `Agent` of `NStepSarsa` learns when its caller takes the steps, and what it refuses.

mod common;

use std::hash::Hash;

use common::Endless;
use reinforcement::environments::{CliffWalking, FrozenLake, Recorder, TimeLimit, WindyGridworld};
use reinforcement::{
    Agent, End, Environment, Learn, Model, NStepSarsa, QTable, ReinforcementError, Sarsa, Schedule,
};

/// The loop a caller with an environment would write: reset, list the actions, step, and tell
/// the agent how each step went.
fn by_hand<E>(
    mut agent: Agent<E::State, E::Action>,
    environment: &mut E,
    episodes: usize,
) -> QTable<E::State, E::Action>
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    for _ in 0..episodes {
        let state = environment.reset();
        let actions = environment.actions(&state);
        let mut action = agent.start(state, &actions).unwrap();
        loop {
            let step = environment.step(&action);
            match step.end {
                Some(End::Terminated) => {
                    agent.terminate(step.reward).unwrap();
                    break;
                }
                Some(End::Truncated) => {
                    let actions = environment.actions(&step.state);
                    agent.truncate(step.reward, &step.state, &actions).unwrap();
                    break;
                }
                None => {
                    let actions = environment.actions(&step.state);
                    action = agent.step(step.reward, step.state, &actions).unwrap();
                }
            }
        }
    }
    assert_eq!(agent.episodes(), episodes);
    assert!(!agent.is_in_episode());
    agent.into_table()
}

/// Every value of every state and action in `model`, bit for bit.
fn values<M>(model: &M, table: &QTable<M::State, M::Action>) -> Vec<u64>
where
    M: Model,
    M::State: Eq + Hash,
    M::Action: Eq + Hash,
{
    let mut values = Vec::new();
    for state in model.states() {
        for action in model.actions(&state) {
            values.push(table.value(&state, &action).to_bits());
        }
    }
    values
}

/// For a few numbers of steps, with the defaults and with schedules, learns with `learn` and by
/// hand in a fresh environment each time, and checks the tables are the same.
fn same_as_learn<E, M>(fresh: impl Fn() -> E, model: &M)
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
    M: Model<State = E::State, Action = E::Action>,
{
    let episodes = 300;
    let epsilon = Schedule::Linear {
        from: 0.5,
        to: 0.05,
        episodes: 200,
    };
    for steps in [1, 2, 3, 8] {
        let plain = NStepSarsa::new().with_steps(steps).with_episodes(episodes);
        let scheduled = plain
            .clone()
            .with_seed(9)
            .with_discount(0.9)
            .with_epsilon(epsilon)
            .with_initial_value(-1.0)
            .with_learning_rate(Schedule::InverseVisits);
        for n_step in [plain, scheduled] {
            let from_learn = n_step.learn(&mut fresh()).unwrap();
            let driven = by_hand(n_step.agent().unwrap(), &mut fresh(), episodes);
            assert_eq!(from_learn.n_states(), driven.n_states(), "{n_step:?}");
            assert_eq!(
                values(model, &from_learn),
                values(model, &driven),
                "{n_step:?}"
            );
        }
    }
}

#[test]
fn driven_by_hand_it_learns_exactly_what_learn_does() {
    same_as_learn(
        || TimeLimit::new(CliffWalking::new(), 100),
        &CliffWalking::new(),
    );
    // The lake slips at random, from a seed of its own.
    same_as_learn(|| FrozenLake::new().with_seed(4), &FrozenLake::new());
}

#[test]
fn episodes_cut_short_are_learned_exactly_as_learn_does() {
    // The goal is 15 steps away at best, so the first episodes are all cut short.
    let fresh = || TimeLimit::new(WindyGridworld::new(), 20);
    let mut recorded = Recorder::new(fresh());
    by_hand(
        NStepSarsa::new().with_steps(3).agent().unwrap(),
        &mut recorded,
        50,
    );
    assert!(
        recorded
            .episodes()
            .iter()
            .any(|episode| episode.end == Some(End::Truncated))
    );
    same_as_learn(fresh, &WindyGridworld::new());
}

#[test]
fn two_steps_can_be_worked_out_by_hand() {
    // Two steps, a discount of a half and a learning rate of a half, one action. The first
    // episode goes from 0 to 1 for a reward of 1, back to 0 for 2, then ends for 3:
    // - After the first step only one reward is known, so nothing is learned.
    // - After the second, state 0 learns from 1 + 2/2 plus a quarter of Q(0), still 0: 2. It
    //   moves halfway, to 1.
    // - The ending: state 1 learns from 2 + 3/2 = 3.5 and moves to 1.75. Then state 0 learns
    //   from the last reward alone, 3, and moves from 1 to 2.
    // The second episode ends on its first step, for 1: state 0 learns from 1 alone, and moves
    // from 2 to 1.5.
    let mut agent = NStepSarsa::new()
        .with_steps(2)
        .with_discount(0.5)
        .with_learning_rate(0.5)
        .agent()
        .unwrap();
    agent.start(0_u8, &[()]).unwrap();
    agent.step(1.0, 1, &[()]).unwrap();
    assert_eq!(agent.table().value(&0, &()), 0.0);
    agent.step(2.0, 0, &[()]).unwrap();
    assert_eq!(agent.table().value(&0, &()), 1.0);
    assert_eq!(agent.table().value(&1, &()), 0.0);
    agent.terminate(3.0).unwrap();
    assert_eq!(agent.table().value(&0, &()), 2.0);
    assert_eq!(agent.table().value(&1, &()), 1.75);

    agent.start(0, &[()]).unwrap();
    agent.terminate(1.0).unwrap();
    assert_eq!(agent.table().value(&0, &()), 1.5);
    assert_eq!(agent.table().value(&1, &()), 1.75);
    assert_eq!(agent.episodes(), 2);
}

#[test]
fn a_cut_off_counts_what_could_have_followed_and_an_ending_does_not() {
    // Three steps, a learning rate of 1 and a discount of a half. State "on" is first learned
    // to be worth 2. Then an episode of two steps, each paying 1, is too short to update
    // anything before it ends. Ended there, "b" learns 1 and "a" 1 + 1/2 = 1.5. Cut short in
    // "on", "b" learns 1 + 2/2 = 2 and "a" 1 + 1/2 + 2/4 = 2.
    fn ended(cut_short: bool) -> (f64, f64) {
        let mut agent = NStepSarsa::new()
            .with_steps(3)
            .with_learning_rate(1.0)
            .with_discount(0.5)
            .agent()
            .unwrap();
        agent.start("on", &[()]).unwrap();
        agent.terminate(2.0).unwrap();
        agent.start("a", &[()]).unwrap();
        agent.step(1.0, "b", &[()]).unwrap();
        assert_eq!(agent.table().value(&"a", &()), 0.0);
        if cut_short {
            agent.truncate(1.0, &"on", &[()]).unwrap();
        } else {
            agent.terminate(1.0).unwrap();
        }
        assert_eq!(agent.episodes(), 2);
        assert_eq!(agent.table().value(&"on", &()), 2.0);
        (
            agent.table().value(&"a", &()),
            agent.table().value(&"b", &()),
        )
    }
    assert_eq!(ended(false), (1.5, 1.0));
    assert_eq!(ended(true), (2.0, 2.0));
}

#[test]
fn a_cut_off_comes_to_the_value_of_going_on() {
    // A reward of 1 a step for ever is worth 2 with a discount of a half: cut off after five
    // steps, any number of steps learns it, as `learn` does.
    for steps in [1, 2, 3, 5, 8] {
        let n_step = NStepSarsa::new()
            .with_steps(steps)
            .with_discount(0.5)
            .with_learning_rate(0.5);
        let table = by_hand(
            n_step.agent().unwrap(),
            &mut TimeLimit::new(Endless, 5),
            100,
        );
        let value = table.value(&(), &());
        assert!((value - 2.0).abs() < 1e-9, "{steps} steps: {value}");
    }
}

#[test]
fn into_table_drops_the_steps_still_waiting() {
    let mut agent = NStepSarsa::new()
        .with_steps(3)
        .with_learning_rate(1.0)
        .agent()
        .unwrap();
    agent.start(0, &[()]).unwrap();
    agent.step(5.0, 1, &[()]).unwrap();
    agent.step(5.0, 2, &[()]).unwrap();
    assert!(agent.is_in_episode());
    let table = agent.into_table();
    for state in 0..3 {
        assert_eq!(table.value(&state, &()), 0.0);
    }
}

/// The same calls each time: 30 episodes of a start and up to three steps, ended in turn by an
/// ending and a cut-off, with three actions in some states. Before each call, `misuse` gets a
/// turn. Returns the first error it gave, the actions taken, the values learned, as bits, and
/// the episodes ended.
fn play(
    agent: &mut Agent<u8, u8>,
    misuse: &dyn Fn(&mut Agent<u8, u8>) -> Option<ReinforcementError>,
) -> (Option<ReinforcementError>, Vec<u8>, Vec<u64>, usize) {
    let mut error = None;
    let mut actions = Vec::new();
    for episode in 0..30_u8 {
        error = error.or_else(|| misuse(agent));
        actions.push(agent.start(episode % 3, &[0, 1, 2]).unwrap());
        for step in 0..episode % 4 {
            error = error.or_else(|| misuse(agent));
            let reward = f64::from(step) - f64::from(*actions.last().unwrap());
            actions.push(agent.step(reward, (episode + step) % 4, &[0, 1]).unwrap());
        }
        error = error.or_else(|| misuse(agent));
        if episode % 2 == 0 {
            agent.terminate(-1.0).unwrap();
        } else {
            agent.truncate(0.5, &3, &[0, 1, 2]).unwrap();
        }
    }
    let values = (0..4)
        .flat_map(|state| (0..3).map(move |action| (state, action)))
        .map(|(state, action)| agent.table().value(&state, &action).to_bits())
        .collect();
    (error, actions, values, agent.episodes())
}

/// The settings `play` is tried with: by visits, so that a refused call that counted a visit
/// would show.
fn n_step(steps: usize) -> NStepSarsa {
    NStepSarsa::new()
        .with_steps(steps)
        .with_epsilon(0.3)
        .with_discount(0.9)
        .with_learning_rate(Schedule::InverseVisits)
}

/// The error `misuse` gives, tried whenever whether an episode is under way is `in_episode`,
/// after checking it changed nothing: the agent goes on to act and learn exactly as one never
/// misused.
fn refused<F>(in_episode: bool, misuse: F) -> ReinforcementError
where
    F: Fn(&mut Agent<u8, u8>) -> Result<(), ReinforcementError>,
{
    let n_step = n_step(2);
    let (_, actions, values, episodes) = play(&mut n_step.agent().unwrap(), &|_| None);
    let (error, misused_actions, misused_values, misused_episodes) =
        play(&mut n_step.agent().unwrap(), &|agent| {
            if agent.is_in_episode() == in_episode {
                misuse(agent).err()
            } else {
                None
            }
        });
    assert_eq!(misused_actions, actions);
    assert_eq!(misused_values, values);
    assert_eq!(misused_episodes, episodes);
    error.expect("refused")
}

#[test]
fn a_step_with_no_episode_under_way_is_refused() {
    let errors = [
        refused(false, |agent| agent.step(0.0, 0, &[0]).map(drop)),
        refused(false, |agent| agent.terminate(0.0)),
        refused(false, |agent| agent.truncate(0.0, &0, &[0])),
    ];
    for error in errors {
        assert!(matches!(error, ReinforcementError::NoEpisode), "{error:?}");
    }
}

#[test]
fn a_start_while_an_episode_is_under_way_is_refused() {
    let error = refused(true, |agent| agent.start(0, &[0]).map(drop));
    assert!(
        matches!(error, ReinforcementError::EpisodeUnderway),
        "{error:?}"
    );
}

#[test]
fn no_actions_to_choose_from_is_refused() {
    let errors = [
        refused(false, |agent| agent.start(0, &[]).map(drop)),
        refused(true, |agent| agent.step(0.0, 0, &[]).map(drop)),
        refused(true, |agent| agent.truncate(0.0, &0, &[])),
    ];
    for error in errors {
        assert!(matches!(error, ReinforcementError::NoActions), "{error:?}");
    }
}

#[test]
fn a_reward_that_is_not_finite_is_refused() {
    for reward in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let errors = [
            refused(true, |agent| agent.step(reward, 0, &[0]).map(drop)),
            refused(true, |agent| agent.terminate(reward)),
            refused(true, |agent| agent.truncate(reward, &0, &[0])),
        ];
        for error in errors {
            assert!(
                matches!(error, ReinforcementError::NonFiniteReward { .. }),
                "{error:?}"
            );
        }
    }
}

#[test]
fn settings_are_checked_as_learn_checks_them() {
    fn invalid(n_step: &NStepSarsa) -> &'static str {
        match n_step.agent::<u8, u8>() {
            Err(ReinforcementError::InvalidParameter { name, .. }) => name,
            other => panic!("expected InvalidParameter, got {other:?}"),
        }
    }
    let n_step = NStepSarsa::new;
    assert_eq!(invalid(&n_step().with_steps(0)), "steps");
    assert_eq!(invalid(&n_step().with_learning_rate(0.0)), "learning_rate");
    assert_eq!(invalid(&n_step().with_discount(1.5)), "discount");
    assert_eq!(
        invalid(&n_step().with_epsilon(Schedule::InverseVisits)),
        "epsilon"
    );
    assert_eq!(
        invalid(&n_step().with_initial_value(f64::NAN)),
        "initial_value"
    );
    assert_eq!(invalid(&n_step().with_episodes(0)), "episodes");
    // The settings come first, as for `learn`.
    assert_eq!(
        invalid(&n_step().with_steps(0).with_discount(2.0)),
        "discount"
    );
}

#[test]
fn one_step_is_the_sarsa_agent_bit_for_bit() {
    // The same calls, the same actions back and the same values, by visits or not.
    for rate in [Schedule::Constant(0.3), Schedule::InverseVisits] {
        let n_step = n_step(1).with_learning_rate(rate).with_seed(5);
        let sarsa = Sarsa::new()
            .with_epsilon(0.3)
            .with_discount(0.9)
            .with_learning_rate(rate)
            .with_seed(5);
        let ours = play(&mut n_step.agent().unwrap(), &|_| None);
        let theirs = play(&mut sarsa.agent().unwrap(), &|_| None);
        assert_eq!(ours.1, theirs.1, "{rate:?}");
        assert_eq!(ours.2, theirs.2, "{rate:?}");
        assert_eq!(ours.3, theirs.3);
    }

    // And over an environment, cut short or not.
    let windy = || TimeLimit::new(WindyGridworld::new(), 30);
    let model = WindyGridworld::new();
    let ours = by_hand(n_step(1).agent().unwrap(), &mut windy(), 200);
    let theirs = by_hand(
        Sarsa::new()
            .with_epsilon(0.3)
            .with_discount(0.9)
            .with_learning_rate(Schedule::InverseVisits)
            .agent()
            .unwrap(),
        &mut windy(),
        200,
    );
    assert_eq!(values(&model, &ours), values(&model, &theirs));
}
