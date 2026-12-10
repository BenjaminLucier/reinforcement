//! What an `Agent` learns when its caller takes the steps, and what it refuses.

use std::hash::Hash;

use reinforcement::environments::{CliffWalking, FrozenLake, Recorder, TimeLimit, WindyGridworld};
use reinforcement::{
    Agent, End, Environment, ExpectedSarsa, Learn, Model, Policy, QLearning, QTable,
    ReinforcementError, Sarsa, Schedule,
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

/// Learns with `learn` and by hand from the same settings, in a fresh environment each time,
/// and checks the tables are the same.
fn same_as_learn<E, M, L>(
    learner: &L,
    agent: Agent<E::State, E::Action>,
    fresh: impl Fn() -> E,
    model: &M,
) where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
    M: Model<State = E::State, Action = E::Action>,
    L: Learn<E, Learned = QTable<E::State, E::Action>>,
{
    let episodes = 300;
    let from_learn = learner.learn(&mut fresh()).unwrap();
    let driven = by_hand(agent, &mut fresh(), episodes);
    assert_eq!(from_learn.n_states(), driven.n_states());
    assert_eq!(values(model, &from_learn), values(model, &driven));
}

/// Checks all three learners, with the default settings but for the episodes and with
/// schedules, against `learn` in a fresh environment from `fresh`.
fn all_same_as_learn<E, M>(fresh: impl Fn() -> E + Copy, model: &M)
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
    M: Model<State = E::State, Action = E::Action>,
{
    let epsilon = Schedule::Linear {
        from: 0.5,
        to: 0.05,
        episodes: 200,
    };
    let sarsa = Sarsa::new().with_episodes(300);
    let scheduled = sarsa
        .clone()
        .with_seed(9)
        .with_discount(0.9)
        .with_epsilon(epsilon)
        .with_learning_rate(Schedule::InverseVisits);
    same_as_learn(&sarsa, sarsa.agent().unwrap(), fresh, model);
    same_as_learn(&scheduled, scheduled.agent().unwrap(), fresh, model);

    let q_learning = QLearning::new().with_episodes(300);
    let scheduled = q_learning
        .clone()
        .with_seed(9)
        .with_discount(0.9)
        .with_epsilon(epsilon)
        .with_learning_rate(Schedule::InverseVisits);
    same_as_learn(&q_learning, q_learning.agent().unwrap(), fresh, model);
    same_as_learn(&scheduled, scheduled.agent().unwrap(), fresh, model);

    let expected = ExpectedSarsa::new().with_episodes(300);
    let scheduled = expected
        .clone()
        .with_seed(9)
        .with_discount(0.9)
        .with_epsilon(epsilon)
        .with_initial_value(-1.0)
        .with_learning_rate(Schedule::InverseVisits);
    same_as_learn(&expected, expected.agent().unwrap(), fresh, model);
    same_as_learn(&scheduled, scheduled.agent().unwrap(), fresh, model);
}

#[test]
fn driven_by_hand_it_learns_exactly_what_learn_does() {
    all_same_as_learn(CliffWalking::new, &CliffWalking::new());
    // The lake slips at random, from a seed of its own.
    all_same_as_learn(|| FrozenLake::new().with_seed(4), &FrozenLake::new());
}

#[test]
fn episodes_cut_short_are_learned_exactly_as_learn_does() {
    // The goal is 15 steps away at best, so the first episodes are all cut short.
    let fresh = || TimeLimit::new(WindyGridworld::new(), 20);
    let mut recorded = Recorder::new(fresh());
    by_hand(Sarsa::new().agent().unwrap(), &mut recorded, 50);
    assert!(
        recorded
            .episodes()
            .iter()
            .any(|episode| episode.end == Some(End::Truncated))
    );
    all_same_as_learn(fresh, &WindyGridworld::new());
}

#[test]
fn each_target_can_be_worked_out_by_hand() {
    // A learning rate of 0.5, a discount of 1 and an epsilon of 0.5. In the first episode each
    // state has one action, so all three learn the same:
    //   a step from 0 to 1 with a reward of 2:  Q(0, x) = 0 + 0.5 * (2 + Q(1, x) - 0) = 1
    //   then terminated with a reward of 4:     Q(1, x) = 0 + 0.5 * (4 - 0) = 2
    // In the second, state 1 also has y, never tried and worth 0. The same step from 0 to 1
    // moves Q(0, x) = 1 halfway to 2 plus the next value, which is:
    //   for Q-learning, the best:               Q(1, x) = 2,        so Q(0, x) = 2.5
    //   for expected SARSA, at epsilon 0.5:     0.5 * 1 + 0.5 * 2,  so Q(0, x) = 2.25
    //   for SARSA, the action it took, here y:  Q(1, y) = 0,        so Q(0, x) = 1.5
    fn walk(agent: &mut Agent<u8, char>) -> char {
        assert_eq!(agent.start(0, &['x']).unwrap(), 'x');
        assert_eq!(agent.step(2.0, 1, &['x']).unwrap(), 'x');
        agent.terminate(4.0).unwrap();
        assert_eq!(agent.table().value(&0, &'x'), 1.0);
        assert_eq!(agent.table().value(&1, &'x'), 2.0);

        agent.start(0, &['x']).unwrap();
        let next = agent.step(2.0, 1, &['x', 'y']).unwrap();
        agent.terminate(0.0).unwrap();
        next
    }

    let mut q_learning = QLearning::new()
        .with_learning_rate(0.5)
        .with_epsilon(0.5)
        .agent()
        .unwrap();
    walk(&mut q_learning);
    assert_eq!(q_learning.table().value(&0, &'x'), 2.5);

    let mut expected = ExpectedSarsa::new()
        .with_learning_rate(0.5)
        .with_epsilon(0.5)
        .agent()
        .unwrap();
    walk(&mut expected);
    assert_eq!(expected.table().value(&0, &'x'), 2.25);

    // The seed is one where SARSA takes the random action y.
    let mut sarsa = Sarsa::new()
        .with_learning_rate(0.5)
        .with_epsilon(0.5)
        .with_seed(11)
        .agent()
        .unwrap();
    assert_eq!(walk(&mut sarsa), 'y');
    assert_eq!(sarsa.table().value(&0, &'x'), 1.5);
}

#[test]
fn a_cut_off_counts_what_could_have_followed_and_an_ending_does_not() {
    // A learning rate of 1 and a discount of 0.5. State "on" is first learned to be worth 2.
    // Then the same step with a reward of 1 is worth 1 if it ended the episode, and
    // 1 + 0.5 * 2 = 2 if it was cut short in "on".
    fn ended(agent: &mut Agent<&'static str, ()>, cut_short: bool) -> f64 {
        agent.start("on", &[()]).unwrap();
        agent.terminate(2.0).unwrap();
        agent.start("before", &[()]).unwrap();
        if cut_short {
            agent.truncate(1.0, &"on", &[()]).unwrap();
        } else {
            agent.terminate(1.0).unwrap();
        }
        assert_eq!(agent.episodes(), 2);
        agent.table().value(&"before", &())
    }
    let sarsa = Sarsa::new().with_learning_rate(1.0).with_discount(0.5);
    let q_learning = QLearning::new().with_learning_rate(1.0).with_discount(0.5);
    let expected = ExpectedSarsa::new()
        .with_learning_rate(1.0)
        .with_discount(0.5);
    for cut_short in [false, true] {
        let worth = if cut_short { 2.0 } else { 1.0 };
        assert_eq!(ended(&mut sarsa.agent().unwrap(), cut_short), worth);
        assert_eq!(ended(&mut q_learning.agent().unwrap(), cut_short), worth);
        assert_eq!(ended(&mut expected.agent().unwrap(), cut_short), worth);
    }
}

#[test]
fn schedules_move_on_once_an_episode_ends() {
    // A learning rate of 1 for episode 0 and 0.5 from then on.
    let rate = Schedule::Linear {
        from: 1.0,
        to: 0.5,
        episodes: 1,
    };
    let mut agent = QLearning::new().with_learning_rate(rate).agent().unwrap();

    // Both steps of episode 0 move all the way.
    agent.start(0, &[()]).unwrap();
    agent.step(4.0, 1, &[()]).unwrap();
    agent.terminate(8.0).unwrap();
    assert_eq!(agent.table().value(&0, &()), 4.0);
    assert_eq!(agent.table().value(&1, &()), 8.0);
    assert_eq!(agent.episodes(), 1);

    // A refused call ends nothing.
    assert!(agent.terminate(0.0).is_err());
    assert_eq!(agent.episodes(), 1);

    // Episode 1 moves halfway, and so does every step of it.
    agent.start(1, &[()]).unwrap();
    agent.step(0.0, 0, &[()]).unwrap();
    assert_eq!(agent.table().value(&1, &()), 8.0 + 0.5 * (4.0 - 8.0));
    agent.truncate(0.0, &1, &[()]).unwrap();
    assert_eq!(agent.table().value(&0, &()), 4.0 + 0.5 * (6.0 - 4.0));
    assert_eq!(agent.episodes(), 2);
}

/// The same calls each time: 20 episodes of a start and a step, ended in turn by an ending and
/// a cut-off. Before each call, `misuse` gets a turn. Returns the first error it gave, the
/// actions taken, the values learned and the episodes ended.
fn play(
    agent: &mut Agent<u8, u8>,
    misuse: &dyn Fn(&mut Agent<u8, u8>) -> Option<ReinforcementError>,
) -> (Option<ReinforcementError>, Vec<u8>, Vec<f64>, usize) {
    let mut error = None;
    let mut actions = Vec::new();
    for episode in 0..20_u8 {
        error = error.or_else(|| misuse(agent));
        actions.push(agent.start(episode % 3, &[0, 1, 2]).unwrap());
        error = error.or_else(|| misuse(agent));
        actions.push(agent.step(1.0, episode % 2, &[0, 1]).unwrap());
        error = error.or_else(|| misuse(agent));
        if episode % 2 == 0 {
            agent.terminate(-1.0).unwrap();
        } else {
            agent.truncate(0.5, &3, &[0, 1]).unwrap();
        }
    }
    let values = (0..4)
        .flat_map(|state| (0..3).map(move |action| (state, action)))
        .map(|(state, action)| agent.table().value(&state, &action))
        .collect();
    (error, actions, values, agent.episodes())
}

/// The error `misuse` gives, tried whenever whether an episode is under way is `in_episode`,
/// after checking it changed nothing: the agent goes on to act and learn exactly as one never
/// misused.
fn refused<F>(in_episode: bool, misuse: F) -> ReinforcementError
where
    F: Fn(&mut Agent<u8, u8>) -> Result<(), ReinforcementError>,
{
    let sarsa = Sarsa::new()
        .with_epsilon(0.3)
        .with_learning_rate(Schedule::InverseVisits);
    let (_, actions, values, episodes) = play(&mut sarsa.agent().unwrap(), &|_| None);
    let (error, misused_actions, misused_values, misused_episodes) =
        play(&mut sarsa.agent().unwrap(), &|agent| {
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
    fn invalid(agent: Result<Agent<u8, u8>, ReinforcementError>) -> &'static str {
        match agent {
            Err(ReinforcementError::InvalidParameter { name, .. }) => name,
            other => panic!("expected InvalidParameter, got {other:?}"),
        }
    }
    assert_eq!(
        invalid(Sarsa::new().with_learning_rate(0.0).agent()),
        "learning_rate"
    );
    assert_eq!(
        invalid(QLearning::new().with_discount(1.5).agent()),
        "discount"
    );
    assert_eq!(
        invalid(
            ExpectedSarsa::new()
                .with_epsilon(Schedule::InverseVisits)
                .agent()
        ),
        "epsilon"
    );
    assert_eq!(
        invalid(Sarsa::new().with_initial_value(f64::NAN).agent()),
        "initial_value"
    );
    assert_eq!(
        invalid(QLearning::new().with_episodes(0).agent()),
        "episodes"
    );
}

#[test]
fn a_loop_of_the_caller_s_own_needs_no_environment() {
    // A porch light, asked every hour what to do. Lit at night it pays 1, lit by day it costs 1,
    // and off it pays nothing. The hours come from the caller's own clock, and a day never
    // ends: at midnight the day is cut short, and the next starts.
    let night = |hour: u8| !(7..19).contains(&hour);
    let reward = |hour: u8, lit: bool| match (lit, night(hour)) {
        (false, _) => 0.0,
        (true, true) => 1.0,
        (true, false) => -1.0,
    };
    let mut agent = Sarsa::new()
        .with_learning_rate(0.5)
        .with_discount(0.5)
        .agent()
        .unwrap();
    for _day in 0..300 {
        let mut lit = agent.start(0, &[false, true]).unwrap();
        for hour in 1..24 {
            lit = agent
                .step(reward(hour - 1, lit), hour, &[false, true])
                .unwrap();
        }
        agent.truncate(reward(23, lit), &0, &[false, true]).unwrap();
    }
    let policy = agent.into_table();
    for hour in 0..24 {
        assert_eq!(
            policy.act(&hour, &[false, true]),
            Some(&night(hour)),
            "at {hour}:00"
        );
    }
}
