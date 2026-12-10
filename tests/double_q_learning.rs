//! What `DoubleQLearning` checks, learns and returns, by `learn` and driven a step at a time.

mod common;

use std::hash::Hash;

use common::{Corridor, Endless, MOVES, Move, OneStep};
use reinforcement::environments::{
    Cell, CliffWalking, Direction, Recorder, TimeLimit, WindyGridworld,
};
use reinforcement::{
    Agent, DoubleQLearning, End, Environment, Learn, Model, Plan, Policy, QLearning, QTable,
    ReinforcementError, Schedule, Step, ValueIteration, evaluate,
};

/// Every value in `table` for the states a model lists, as bits, to compare exactly.
fn bits<M>(table: &QTable<M::State, M::Action>, model: &M) -> Vec<u64>
where
    M: Model,
    M::State: Eq + Hash,
    M::Action: Eq + Hash,
{
    let mut bits = Vec::new();
    for state in model.states() {
        for action in model.actions(&state) {
            bits.push(table.value(&state, &action).to_bits());
        }
    }
    bits
}

/// The loop a caller with an environment would write, telling `agent` each step.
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

/// Random numbers of the test's own, the same on every machine: a 64-bit linear congruential
/// generator with Knuth's MMIX constants.
struct Noise {
    state: u64,
}

impl Noise {
    /// From 0 up to, but not including, 1: the top 53 bits of the next number.
    fn unit(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64 exactly")]
        let top = (self.state >> 11) as f64;
        top / 9_007_199_254_740_992.0
    }

    /// Close to normal, with a mean of 0 and a standard deviation of 1: twelve uniform numbers
    /// added up, less 6. Only adding, so the same on every machine.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Place {
    A,
    B,
}

const LEFT: u8 = 0;
const RIGHT: u8 = 1;

/// Sutton and Barto's example 6.7. From A, right ends the episode with nothing, and left leads
/// to B with nothing. From B each of 10 actions ends the episode with a reward drawn from a
/// normal distribution with a mean of -0.1 and a standard deviation of 1. Left is worth -0.1
/// and right 0, but the best of B's ten noisy estimates is more often too high than too low.
struct Example {
    noise: Noise,
    place: Place,
}

impl Example {
    fn new(seed: u64) -> Self {
        Self {
            noise: Noise { state: seed },
            place: Place::A,
        }
    }
}

impl Environment for Example {
    type State = Place;
    type Action = u8;

    fn reset(&mut self) -> Place {
        self.place = Place::A;
        Place::A
    }

    fn actions(&self, state: &Place) -> Vec<u8> {
        match state {
            Place::A => vec![LEFT, RIGHT],
            Place::B => (0..10).collect(),
        }
    }

    fn step(&mut self, action: &u8) -> Step<Place> {
        let (state, reward, end) = match (self.place, *action) {
            (Place::A, LEFT) => (Place::B, 0.0, None),
            (Place::A, _) => (Place::A, 0.0, Some(End::Terminated)),
            (Place::B, _) => (Place::B, self.noise.normal() - 0.1, Some(End::Terminated)),
        };
        self.place = state;
        Step { state, reward, end }
    }
}

/// For each of the first `episodes` episodes, the share of `runs` runs that went left from A,
/// learning with `learner` seeded with the run's number, in an example seeded the same.
fn left_shares<L>(learner: impl Fn(u64) -> L, runs: u64, episodes: usize) -> Vec<f64>
where
    L: Learn<Recorder<Example>>,
{
    let mut lefts = vec![0u32; episodes];
    for run in 0..runs {
        let mut example = Recorder::new(Example::new(run));
        learner(run).learn(&mut example).unwrap();
        for (left, episode) in lefts.iter_mut().zip(example.episodes()) {
            // Left goes on to B, a second step; right ends at once.
            if episode.length == 2 {
                *left += 1;
            }
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "a few thousand runs")]
    let runs = runs as f64;
    lefts
        .into_iter()
        .map(|left| f64::from(left) / runs)
        .collect()
}

fn mean(shares: &[f64]) -> f64 {
    #[expect(clippy::cast_precision_loss, reason = "a few hundred episodes")]
    let count = shares.len() as f64;
    shares.iter().sum::<f64>() / count
}

#[test]
fn it_is_misled_by_noise_far_less_than_q_learning() {
    // The book's settings: a learning rate of 0.1, an epsilon of 0.1, no discount, 300
    // episodes. Epsilon alone takes left 5% of the time.
    let runs = 1_000;
    let q_learning = left_shares(
        |seed| QLearning::new().with_episodes(300).with_seed(seed),
        runs,
        300,
    );
    let double = left_shares(
        |seed| DoubleQLearning::new().with_episodes(300).with_seed(seed),
        runs,
        300,
    );
    // Measured over 1,000 runs, the share that went left: in episodes 10 to 49, 0.89 for
    // Q-learning and 0.22 for double Q-learning; at its highest, 0.95 at episode 20, against
    // 0.51 at episode 0, where both are a coin's toss between two actions valued alike; in the
    // last 50 episodes, 0.128 against 0.068, near the 0.05 that epsilon takes left anyway.
    let (q_early, double_early) = (mean(&q_learning[10..50]), mean(&double[10..50]));
    assert!(q_early > 0.8, "{q_early}");
    assert!(double_early < 0.3, "{double_early}");
    let q_peak = q_learning.iter().copied().fold(0.0, f64::max);
    let double_after = double[5..].iter().copied().fold(0.0, f64::max);
    assert!(q_peak > 0.9, "{q_peak}");
    assert!(double_after < 0.5, "{double_after}");
    let (q_late, double_late) = (mean(&q_learning[250..]), mean(&double[250..]));
    assert!(q_late > 0.1, "{q_late}");
    assert!(double_late < 0.085, "{double_late}");
}

/// How many steps learning took through the wind, with a learning rate of a half under a
/// limit of 1,000, and what the learned policy's way through is worth.
fn through_the_wind<L>(learner: &L) -> (usize, f64)
where
    L: Learn<Recorder<TimeLimit<WindyGridworld>>, Learned = QTable<Cell, Direction>>,
{
    let mut learning = Recorder::new(TimeLimit::new(WindyGridworld::new(), 1_000));
    let policy = learner.learn(&mut learning).unwrap();
    let steps = learning
        .episodes()
        .iter()
        .map(|episode| episode.length)
        .sum();
    let played = evaluate(
        &policy,
        &mut TimeLimit::new(WindyGridworld::new(), 1_000),
        1,
    )
    .unwrap();
    (steps, played.mean_return)
}

#[test]
fn where_nothing_misleads_it_it_learns_more_slowly_than_q_learning() {
    // The wind has no noise. After 200 episodes on seeds 0 to 9, measured: Q-learning takes the
    // 15-step way on every seed, after 7,781 to 7,911 steps. Double Q-learning takes 9,672 to
    // 13,409 steps, and its policy takes the 15-step way on 1 seed, 16 to 18 steps on 7, and
    // doesn't reach the goal on 2. Each table is updated half as often as Q-learning's one.
    let mut double_steps = Vec::new();
    for seed in 0..10 {
        let q_learning = QLearning::new()
            .with_learning_rate(0.5)
            .with_episodes(200)
            .with_seed(seed);
        let double = DoubleQLearning::new()
            .with_learning_rate(0.5)
            .with_episodes(200)
            .with_seed(seed);
        let (q_steps, q_return) = through_the_wind(&q_learning);
        let (steps, played) = through_the_wind(&double);
        assert_eq!(q_return, -15.0, "seed {seed}");
        assert!(steps * 10 > q_steps * 12, "seed {seed}: {steps} {q_steps}");
        double_steps.push((steps, played));
    }
    let best = double_steps
        .iter()
        .filter(|(_, played)| (*played + 15.0).abs() < 1e-9)
        .count();
    assert!(best <= 3, "{double_steps:?}");
}

#[test]
fn it_reaches_the_values_value_iteration_works_out() {
    // With an epsilon of a half and a learning rate of a half, after 1,000 episodes under a
    // limit of 1,000, every state and action along the best way is worth what value iteration
    // works out, exactly as measured: -15 from the start through the wind, -13 on the cliff.
    // Its values don't depend on epsilon, as Q-learning's don't, and the random half of the
    // actions tries every action often enough for both tables to learn it.
    let double = DoubleQLearning::new()
        .with_learning_rate(0.5)
        .with_epsilon(0.5)
        .with_episodes(1_000);

    let windy = WindyGridworld::new();
    let planned = ValueIteration::new().plan(&windy).unwrap();
    let learned = double
        .learn(&mut TimeLimit::new(WindyGridworld::new(), 1_000))
        .unwrap();
    let mut walk = WindyGridworld::new();
    let mut state = walk.reset();
    for _ in 0..15 {
        let directions = walk.actions(&state);
        let direction = *learned.act(&state, &directions).unwrap();
        let best = planned.value(&state, planned.act(&state, &directions).unwrap());
        let ours = learned.value(&state, &direction);
        assert!(
            (ours - best).abs() < 1e-9,
            "{state:?}: {ours} against {best}"
        );
        state = walk.step(&direction).state;
    }
    assert_eq!(state, WindyGridworld::GOAL);

    let cliff = CliffWalking::new();
    let planned = ValueIteration::new().plan(&cliff).unwrap();
    let learned = double
        .learn(&mut TimeLimit::new(CliffWalking::new(), 1_000))
        .unwrap();
    let mut walk = CliffWalking::new();
    let mut state = walk.reset();
    let mut steps = 0;
    loop {
        let directions = walk.actions(&state);
        let direction = *learned.act(&state, &directions).unwrap();
        let best = planned.value(&state, planned.act(&state, &directions).unwrap());
        let ours = learned.value(&state, &direction);
        assert!(
            (ours - best).abs() < 1e-9,
            "{state:?}: {ours} against {best}"
        );
        let step = walk.step(&direction);
        steps += 1;
        if step.end.is_some() {
            break;
        }
        state = step.state;
    }
    assert_eq!(steps, 13);
}

#[test]
fn along_a_chain_by_hand() {
    // A learning rate of a half, no discount, no random actions: "a" leads to "b" for 0, and
    // "b" ends for 1, twice. Each call draws the coin before anything else, then each choice
    // of an action draws one number for epsilon: one action each, so no ties. Worked out from
    // the crate's random numbers, the coins for the four updates (a, b, a, b) are:
    // - seed 0: first, second, first, second;
    // - seed 5: second, first, first, second.
    //
    // Seed 0. Episode 1: Q1(a) = 0 + (0 + Q2(b) - 0) / 2 = 0, Q2(b) = (1 - 0) / 2 = 0.5, so
    // the mean of b is 0.25. Episode 2: Q1(a) = 0 + (0 + Q2(b) - 0) / 2 = 0.25, mean 0.125.
    // Q2(b) = 0.5 + (1 - 0.5) / 2 = 0.75, Q1(b) still 0, mean 0.375.
    //
    // Seed 5. Episode 1: Q2(a) = 0, Q1(b) = 0.5. Episode 2: Q1(a) learns from Q2(b), still 0:
    // 0, and the mean of a is 0. Q2(b) = 0.5, and the mean of b is 0.5.
    //
    // Q-learning, one table: a = 0, b = 0.5, then a = 0.25 and b = 0.75.
    let chain = |seed| {
        let double = DoubleQLearning::new()
            .with_learning_rate(0.5)
            .with_epsilon(0.0)
            .with_seed(seed);
        let mut agent = double.agent().unwrap();
        let mut seen = Vec::new();
        for _ in 0..2 {
            agent.start("a", &["go"]).unwrap();
            agent.step(0.0, "b", &["go"]).unwrap();
            agent.terminate(1.0).unwrap();
            seen.push((
                agent.table().value(&"a", &"go"),
                agent.table().value(&"b", &"go"),
            ));
        }
        seen
    };
    assert_eq!(chain(0), [(0.0, 0.25), (0.125, 0.375)]);
    assert_eq!(chain(5), [(0.0, 0.25), (0.0, 0.5)]);
}

#[test]
fn each_table_learns_from_the_other_s_value_of_its_own_best() {
    // Seed 38, a learning rate of a half and an epsilon of a half. "b" has "x", which pays 1,
    // and "y", which pays 3, then ends. Worked out from the crate's random numbers:
    // - Episode 1 takes "y" (a tie, settled at random) and the coin picks the first table:
    //   Q1(b, y) = 3 / 2 = 1.5.
    // - Episode 2 takes "x" at random, the second: Q2(b, x) = 1 / 2 = 0.5.
    // - Episode 3 takes "y" at random, the first: Q1(b, y) = 1.5 + (3 - 1.5) / 2 = 2.25.
    // - Episode 4 starts in "a" and steps to "b" for 0, and the coin picks the second table.
    //   The second values "x" most in "b" (0.5 against an untried 0), and the first values
    //   "x" at 0, never having updated it: Q2(a) = (0 + 0) / 2 = 0.
    // Had it learned from the highest value of the first table in "b", 2.25, as it would
    // without the split, Q2(a) would be 1.125; from the highest of its own, 0.5, it would be
    // 0.25.
    let double = DoubleQLearning::new()
        .with_learning_rate(0.5)
        .with_epsilon(0.5)
        .with_seed(38);
    let mut agent = double.agent().unwrap();
    let pays = |action: &str| if action == "x" { 1.0 } else { 3.0 };
    let mut taken = Vec::new();
    for _ in 0..3 {
        let action = agent.start("b", &["x", "y"]).unwrap();
        taken.push(action);
        agent.terminate(pays(action)).unwrap();
    }
    assert_eq!(taken, ["y", "x", "y"]);
    agent.start("a", &["go"]).unwrap();
    agent.step(0.0, "b", &["x", "y"]).unwrap();
    // A pair one table never updated counts at the initial value in the mean.
    assert_eq!(agent.table().value(&"b", &"x"), 0.25);
    assert_eq!(agent.table().value(&"b", &"y"), 1.125);
    assert_eq!(agent.table().value(&"a", &"go"), 0.0);
}

#[test]
fn by_visits_each_table_counts_its_own_updates() {
    // Seed 6, by visits, no random actions: one step that ends, paying 2, 4, then 6. The coins
    // are first, first, second. The first table averages 2 and 4, 3; the second has 6; the mean
    // is 4.5. Had the count been shared, the second table would have moved a third of the way
    // to 6, 2, and the mean would be 2.5.
    let double = DoubleQLearning::new()
        .with_learning_rate(Schedule::InverseVisits)
        .with_epsilon(0.0)
        .with_seed(6);
    let mut agent = double.agent().unwrap();
    for reward in [2.0, 4.0, 6.0] {
        agent.start((), &["only"]).unwrap();
        agent.terminate(reward).unwrap();
    }
    assert_eq!(agent.table().value(&(), &"only"), 4.5);
}

#[test]
fn a_cut_off_learns_from_where_it_stopped_and_an_ending_does_not() {
    // A learning rate of a half, everything worth 3 to start with, one step that pays 1. These
    // don't depend on the coin: one table moves, the other stays at 3.
    // - Cut short in "b": 3 + (1 + 3 - 3) / 2 = 3.5, and the mean is 3.25.
    // - Ended: 3 + (1 - 3) / 2 = 2, and the mean is 2.5.
    let double = DoubleQLearning::new()
        .with_learning_rate(0.5)
        .with_initial_value(3.0);
    let mut cut = double.agent().unwrap();
    cut.start("a", &["go"]).unwrap();
    cut.truncate(1.0, &"b", &["go"]).unwrap();
    assert_eq!(cut.table().value(&"a", &"go"), 3.25);
    assert!(!cut.is_in_episode());

    let mut ended = double.agent().unwrap();
    ended.start("a", &["go"]).unwrap();
    ended.terminate(1.0).unwrap();
    assert_eq!(ended.table().value(&"a", &"go"), 2.5);
    assert_eq!(ended.episodes(), 1);

    // The same through `learn`: one episode that pays 2 and ends, from 0, gives a half.
    let mut once = OneStep {
        reward: 2.0,
        actions: vec![7],
    };
    let table = double
        .with_initial_value(0.0)
        .with_episodes(1)
        .learn(&mut once)
        .unwrap();
    assert_eq!(table.value(&(), &7), 0.5);
}

#[test]
fn a_time_limit_leaves_the_values_alone() {
    // A reward of 1 a step for ever, with a discount of a half: worth 2, cut short after five
    // steps or not. Taken for an ending, the cut would give 5/3.
    let table = DoubleQLearning::new()
        .with_discount(0.5)
        .with_learning_rate(0.5)
        .with_episodes(200)
        .learn(&mut TimeLimit::new(Endless, 5))
        .unwrap();
    let value = table.value(&(), &());
    assert!((value - 2.0).abs() < 1e-9, "{value}");
}

#[test]
fn the_same_seed_gives_the_same_table() {
    let learn = |seed| {
        let double = DoubleQLearning::new().with_episodes(300).with_seed(seed);
        double
            .learn(&mut TimeLimit::new(WindyGridworld::new(), 50))
            .unwrap()
    };
    let model = WindyGridworld::new();
    assert_eq!(bits(&learn(4), &model), bits(&learn(4), &model));
    assert_ne!(bits(&learn(4), &model), bits(&learn(5), &model));
}

#[test]
fn settings_are_checked_when_learning_starts() {
    fn invalid(double: &DoubleQLearning) -> &'static str {
        let names = [
            match double.learn(&mut CliffWalking::new()) {
                Err(ReinforcementError::InvalidParameter { name, .. }) => name,
                other => panic!("expected InvalidParameter, got {other:?}"),
            },
            match double.agent::<u8, u8>() {
                Err(ReinforcementError::InvalidParameter { name, .. }) => name,
                other => panic!("expected InvalidParameter, got {other:?}"),
            },
        ];
        assert_eq!(names[0], names[1]);
        names[0]
    }
    let double = DoubleQLearning::new;
    assert_eq!(invalid(&double().with_learning_rate(0.0)), "learning_rate");
    assert_eq!(invalid(&double().with_learning_rate(1.5)), "learning_rate");
    assert_eq!(invalid(&double().with_discount(-0.1)), "discount");
    assert_eq!(invalid(&double().with_discount(f64::NAN)), "discount");
    assert_eq!(
        invalid(&double().with_epsilon(Schedule::InverseVisits)),
        "epsilon"
    );
    assert_eq!(invalid(&double().with_epsilon(1.5)), "epsilon");
    assert_eq!(
        invalid(&double().with_initial_value(f64::INFINITY)),
        "initial_value"
    );
    assert_eq!(invalid(&double().with_episodes(0)), "episodes");
}

#[test]
fn driven_by_hand_it_learns_exactly_what_learn_does() {
    // Ending on its own on the cliff, and cut short in the wind, with schedules too.
    let plain = DoubleQLearning::new().with_episodes(300);
    let scheduled = plain
        .clone()
        .with_seed(9)
        .with_discount(0.9)
        .with_initial_value(-1.0)
        .with_epsilon(Schedule::Linear {
            from: 0.5,
            to: 0.05,
            episodes: 200,
        })
        .with_learning_rate(Schedule::InverseVisits);
    for double in [plain, scheduled] {
        let model = CliffWalking::new();
        let learned = double.learn(&mut CliffWalking::new()).unwrap();
        let driven = by_hand(double.agent().unwrap(), &mut CliffWalking::new(), 300);
        assert_eq!(learned.n_states(), driven.n_states());
        assert_eq!(bits(&learned, &model), bits(&driven, &model));

        let windy = || TimeLimit::new(WindyGridworld::new(), 20);
        let model = WindyGridworld::new();
        let learned = double.learn(&mut windy()).unwrap();
        let driven = by_hand(double.agent().unwrap(), &mut windy(), 300);
        assert_eq!(bits(&learned, &model), bits(&driven, &model));
    }
}

#[test]
fn into_table_gives_the_table_the_agent_shows() {
    let mut agent = DoubleQLearning::new().agent().unwrap();
    let mut corridor = Corridor::new(4);
    for _ in 0..20 {
        let mut action = agent.start(corridor.reset(), &MOVES).unwrap();
        loop {
            let step = corridor.step(&action);
            if step.end.is_some() {
                agent.terminate(step.reward).unwrap();
                break;
            }
            action = agent.step(step.reward, step.state, &MOVES).unwrap();
        }
    }
    let shown: Vec<u64> = (0..4u8)
        .flat_map(|square| MOVES.map(|step| agent.table().value(&square, &step).to_bits()))
        .collect();
    let states = agent.table().n_states();
    let table = agent.into_table();
    let taken: Vec<u64> = (0..4u8)
        .flat_map(|square| MOVES.map(|step| table.value(&square, &step).to_bits()))
        .collect();
    assert_eq!(shown, taken);
    assert_eq!(states, table.n_states());
    assert!(table.value(&0, &Move::Right) < 0.0);
}

#[test]
fn a_refused_call_changes_nothing() {
    // Two agents told the same episodes, one of them also told a reward that isn't finite and a
    // step with no actions, each refused. They choose the same actions and learn the same
    // values: the refused calls tossed no coin and drew no random numbers.
    let double = DoubleQLearning::new().with_epsilon(0.3);
    let play = |misuse: bool| {
        let mut agent = double.agent::<u8, u8>().unwrap();
        let mut chosen = Vec::new();
        for episode in 0..20u8 {
            if misuse {
                assert!(agent.terminate(1.0).is_err());
                assert!(agent.start(0, &[]).is_err());
            }
            let mut action = agent.start(0, &[0, 1]).unwrap();
            for state in 1..4u8 {
                if misuse {
                    assert!(agent.step(f64::NAN, state, &[0, 1]).is_err());
                    assert!(agent.step(1.0, state, &[]).is_err());
                    assert!(agent.truncate(1.0, &state, &[]).is_err());
                    assert!(agent.terminate(f64::INFINITY).is_err());
                    assert!(agent.start(0, &[0, 1]).is_err());
                }
                chosen.push(action);
                let reward = f64::from(action) - f64::from(episode % 3);
                action = agent.step(reward, state * 2 + action, &[0, 1]).unwrap();
            }
            agent.terminate(f64::from(action)).unwrap();
        }
        let values: Vec<u64> = (0..10u8)
            .flat_map(|state| [0, 1].map(|action| agent.table().value(&state, &action).to_bits()))
            .collect();
        (chosen, values, agent.episodes())
    };
    assert_eq!(play(true), play(false));
}
