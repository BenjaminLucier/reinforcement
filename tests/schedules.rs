//! How schedules change epsilon and the learning rate while learning, and what an initial value
//! does.

mod common;

use common::{Corridor, Move};
use reinforcement::{
    Environment, ExpectedSarsa, Learn, Policy, QLearning, ReinforcementError, Sarsa, Schedule, Step,
};

/// One step, then the episode is over. The reward is 1 the first time, 0 the next, and so on.
struct Alternating {
    episode: u32,
}

impl Environment for Alternating {
    type State = ();
    type Action = ();

    fn reset(&mut self) {}

    fn actions(&self, _state: &()) -> Vec<()> {
        vec![()]
    }

    fn step(&mut self, _action: &()) -> Step<()> {
        self.episode += 1;
        Step {
            state: (),
            reward: f64::from(self.episode % 2),
            end: Some(reinforcement::End::Terminated),
        }
    }
}

/// One step, then the episode is over. Each arm pays what it is listed at.
struct Arms {
    pays: Vec<f64>,
}

impl Environment for Arms {
    type State = ();
    type Action = usize;

    fn reset(&mut self) {}

    fn actions(&self, _state: &()) -> Vec<usize> {
        (0..self.pays.len()).collect()
    }

    fn step(&mut self, action: &usize) -> Step<()> {
        Step {
            state: (),
            reward: self.pays[*action],
            end: Some(reinforcement::End::Terminated),
        }
    }
}

fn invalid<L: Learn<Corridor>>(learner: &L) -> &'static str
where
    L::Learned: std::fmt::Debug,
{
    match learner.learn(&mut Corridor::new(3)) {
        Err(ReinforcementError::InvalidParameter { name, .. }) => name,
        other => panic!("expected InvalidParameter, got {other:?}"),
    }
}

#[test]
fn a_constant_schedule_is_the_same_as_a_number() {
    let learn = |sarsa: Sarsa| {
        let table = sarsa.with_episodes(300).learn(&mut Corridor::new(5));
        let table = table.unwrap();
        (0..4)
            .map(|square| table.value(&square, &Move::Right))
            .collect::<Vec<_>>()
    };
    let number = Sarsa::new().with_epsilon(0.3).with_learning_rate(0.5);
    let schedule = Sarsa::new()
        .with_epsilon(Schedule::Constant(0.3))
        .with_learning_rate(Schedule::Constant(0.5));
    assert_eq!(number, schedule);
    assert_eq!(learn(number), learn(schedule));
}

#[test]
fn an_epsilon_that_falls_to_nothing_leaves_the_values_of_the_best_way() {
    // Expected SARSA's values allow for its random moves: -127/27 with half of them random.
    // Once there are none left, they are the cost of the shortest way out.
    let learn = |epsilon: Schedule| {
        ExpectedSarsa::new()
            .with_epsilon(epsilon)
            .with_learning_rate(1.0)
            .with_episodes(400)
            .learn(&mut Corridor::new(4))
            .unwrap()
            .value(&0, &Move::Right)
    };
    let constant = learn(Schedule::Constant(0.5));
    assert!(
        (constant + 127.0 / 27.0).abs() < 1e-9,
        "constant {constant}"
    );

    let falling = learn(Schedule::Linear {
        from: 0.5,
        to: 0.0,
        episodes: 200,
    });
    assert_eq!(falling, -3.0);

    let decaying = learn(Schedule::Exponential {
        from: 0.5,
        to: 0.0,
        decay: 0.9,
    });
    assert!((decaying + 3.0).abs() < 1e-6, "decaying {decaying}");
}

#[test]
fn a_learning_rate_by_visits_makes_a_value_the_average_of_what_was_seen() {
    // Rewards of 1 and 0 in turn average a half. A fixed rate of 0.1 never settles there.
    let learn = |rate: Schedule| {
        QLearning::new()
            .with_learning_rate(rate)
            .with_episodes(1_000)
            .learn(&mut Alternating { episode: 0 })
            .unwrap()
            .value(&(), &())
    };
    let averaged = learn(Schedule::InverseVisits);
    assert!((averaged - 0.5).abs() < 1e-12, "averaged {averaged}");
    let fixed = learn(Schedule::Constant(0.1));
    assert!((fixed - 0.5).abs() > 0.02, "fixed {fixed}");
}

#[test]
fn a_learning_rate_that_falls_settles_closer_than_one_that_stays() {
    let learn = |rate: Schedule| {
        Sarsa::new()
            .with_learning_rate(rate)
            .with_episodes(1_000)
            .learn(&mut Alternating { episode: 0 })
            .unwrap()
            .value(&(), &())
    };
    let falling = learn(Schedule::Linear {
        from: 0.5,
        to: 0.001,
        episodes: 800,
    });
    let fixed = learn(Schedule::Constant(0.5));
    assert!((falling - 0.5).abs() < 0.01, "falling {falling}");
    assert!((fixed - 0.5).abs() > 0.1, "fixed {fixed}");
}

#[test]
fn schedules_out_of_range_are_refused() {
    let linear = |from, to, episodes| Schedule::Linear { from, to, episodes };
    let exponential = |from, to, decay| Schedule::Exponential { from, to, decay };

    assert_eq!(
        invalid(&Sarsa::new().with_epsilon(linear(1.5, 0.0, 10))),
        "epsilon"
    );
    assert_eq!(
        invalid(&Sarsa::new().with_epsilon(linear(0.5, -0.1, 10))),
        "epsilon"
    );
    assert_eq!(
        invalid(&QLearning::new().with_epsilon(linear(0.5, 0.1, 0))),
        "epsilon"
    );
    assert_eq!(
        invalid(&QLearning::new().with_epsilon(exponential(0.5, 0.1, 1.5))),
        "epsilon"
    );
    assert_eq!(
        invalid(&ExpectedSarsa::new().with_epsilon(exponential(0.5, f64::NAN, 0.5))),
        "epsilon"
    );
    assert_eq!(
        invalid(&ExpectedSarsa::new().with_epsilon(Schedule::InverseVisits)),
        "epsilon"
    );
    // A learning rate must stay above 0.
    assert_eq!(
        invalid(&Sarsa::new().with_learning_rate(linear(0.5, 0.0, 10))),
        "learning_rate"
    );
    assert_eq!(
        invalid(&Sarsa::new().with_learning_rate(exponential(0.5, 0.1, -0.5))),
        "learning_rate"
    );
}

#[test]
fn what_was_never_tried_is_worth_the_initial_value() {
    let table = Sarsa::new()
        .with_initial_value(2.5)
        .with_episodes(10)
        .learn(&mut Corridor::new(3))
        .unwrap();
    assert_eq!(table.value(&200, &Move::Left), 2.5);
    assert_ne!(table.value(&0, &Move::Right), 2.5);
}

#[test]
fn a_high_initial_value_gets_every_action_tried() {
    let pays = vec![0.2, 0.5, 1.0, 0.3];
    // With no random actions and values starting at 0, whichever arm is pulled first looks
    // best from then on.
    let stuck = (0..20).any(|seed| {
        let greedy = QLearning::new().with_epsilon(0.0).with_seed(seed);
        let table = greedy.learn(&mut Arms { pays: pays.clone() }).unwrap();
        table.act(&(), &[0, 1, 2, 3]) != Some(&2)
    });
    assert!(stuck);

    // Starting above anything an arm pays, each untried arm looks better than the tried ones.
    for seed in 0..20 {
        let hopeful = QLearning::new()
            .with_epsilon(0.0)
            .with_initial_value(5.0)
            .with_seed(seed);
        let table = hopeful.learn(&mut Arms { pays: pays.clone() }).unwrap();
        assert_eq!(table.act(&(), &[0, 1, 2, 3]), Some(&2), "seed {seed}");
        for arm in 0..4 {
            assert!(table.value(&(), &arm) < 5.0, "arm {arm} was never pulled");
        }
    }
}

#[test]
fn an_initial_value_that_is_not_finite_is_refused() {
    assert_eq!(
        invalid(&Sarsa::new().with_initial_value(f64::INFINITY)),
        "initial_value"
    );
    assert_eq!(
        invalid(&QLearning::new().with_initial_value(f64::NAN)),
        "initial_value"
    );
}
