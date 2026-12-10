//! What `DynaQ` checks, learns and returns, by `learn` and driven a step at a time.

mod common;

use std::hash::Hash;

use common::OneStep;
use reinforcement::environments::{
    CliffWalking, Direction, FrozenLake, Recorder, Taxi, TimeLimit, WindyGridworld,
};
use reinforcement::{
    Agent, DynaQ, End, Environment, Learn, Model, Plan, Policy, QLearning, QTable,
    ReinforcementError, Schedule, ValueIteration, evaluate,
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
    agent.into_table()
}

/// The return of the learned policy on the cliff or the windy grid, under a limit of 100 steps,
/// and how many steps learning took, over `episodes` episodes with `planning_steps`.
fn after<E>(
    fresh: impl Fn() -> E,
    planning_steps: usize,
    episodes: usize,
    seed: u64,
) -> (f64, usize)
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash,
{
    let dyna = DynaQ::new()
        .with_planning_steps(planning_steps)
        .with_learning_rate(0.5)
        .with_episodes(episodes)
        .with_seed(seed);
    let mut learning = Recorder::new(TimeLimit::new(fresh(), 100));
    let policy = dyna.learn(&mut learning).unwrap();
    let steps = learning
        .episodes()
        .iter()
        .map(|episode| episode.length)
        .sum();
    let played = evaluate(&policy, &mut TimeLimit::new(fresh(), 100), 1).unwrap();
    (played.mean_return, steps)
}

#[test]
fn no_planning_is_q_learning_bit_for_bit() {
    // Cut short or not, by visits or not, a schedule or a number.
    let settings = [
        (Schedule::Constant(0.1), Schedule::Constant(0.1), 1.0),
        (
            Schedule::InverseVisits,
            Schedule::Linear {
                from: 0.5,
                to: 0.01,
                episodes: 300,
            },
            0.9,
        ),
    ];
    for (rate, epsilon, discount) in settings {
        let dyna = DynaQ::new()
            .with_planning_steps(0)
            .with_learning_rate(rate)
            .with_epsilon(epsilon)
            .with_discount(discount)
            .with_episodes(500)
            .with_seed(3);
        let q_learning = QLearning::new()
            .with_learning_rate(rate)
            .with_epsilon(epsilon)
            .with_discount(discount)
            .with_episodes(500)
            .with_seed(3);

        let cliff = || TimeLimit::new(CliffWalking::new(), 30);
        let ours = dyna.learn(&mut cliff()).unwrap();
        let theirs = q_learning.learn(&mut cliff()).unwrap();
        let model = CliffWalking::new();
        assert!(ours.value(&CliffWalking::START, &Direction::Up) != 0.0);
        assert_eq!(bits(&ours, &model), bits(&theirs, &model), "cliff {rate:?}");

        let windy = || TimeLimit::new(WindyGridworld::new(), 50);
        let ours = dyna.learn(&mut windy()).unwrap();
        let theirs = q_learning.learn(&mut windy()).unwrap();
        let model = WindyGridworld::new();
        assert_eq!(bits(&ours, &model), bits(&theirs, &model), "windy {rate:?}");

        let taxi = || TimeLimit::new(Taxi::new(), 200);
        let ours = dyna.learn(&mut taxi()).unwrap();
        let theirs = q_learning.learn(&mut taxi()).unwrap();
        let model = Taxi::new();
        assert_eq!(bits(&ours, &model), bits(&theirs, &model), "taxi {rate:?}");
    }
}

#[test]
fn planning_finds_the_shortest_way_along_the_cliff_in_fewer_episodes_and_steps() {
    // 30 episodes, a learning rate of a half, a limit of 100 steps. Measured: with no planning
    // the learned policy never reaches the goal on any of these seeds (-100, cut short), and
    // learning takes 1,847 to 2,040 steps. With 5 planning steps it takes the 13-step way on
    // every seed, after 912 to 958 steps; with 50, after 682 to 787.
    for seed in 0..5 {
        let (none, none_steps) = after(CliffWalking::new, 0, 30, seed);
        let (five, five_steps) = after(CliffWalking::new, 5, 30, seed);
        let (fifty, fifty_steps) = after(CliffWalking::new, 50, 30, seed);
        assert_eq!(none, -100.0, "seed {seed}");
        assert_eq!((five, fifty), (-13.0, -13.0), "seed {seed}");
        assert!(
            five_steps * 10 < none_steps * 6,
            "seed {seed}: {five_steps} {none_steps}"
        );
        assert!(
            fifty_steps < five_steps,
            "seed {seed}: {fifty_steps} {five_steps}"
        );
    }
}

#[test]
fn planning_finds_the_way_through_the_wind_in_fewer_episodes_and_steps() {
    // 50 episodes, as above. Measured: with no planning, never the goal, after 3,500 to 3,641
    // steps. With 5 planning steps, the 15-step way on every seed after 2,148 to 2,206 steps.
    for seed in 0..5 {
        let (none, none_steps) = after(WindyGridworld::new, 0, 50, seed);
        let (five, five_steps) = after(WindyGridworld::new, 5, 50, seed);
        assert_eq!(none, -100.0, "seed {seed}");
        assert_eq!(five, -15.0, "seed {seed}");
        assert!(
            five_steps * 10 < none_steps * 7,
            "seed {seed}: {five_steps} {none_steps}"
        );
    }
}

#[test]
fn one_step_and_its_planning_updates_by_hand() {
    // A learning rate of a half, a discount of 1 and 3 planning steps, with everything worth 4
    // to start with. From "a" a step to "b" pays 1, and "b" can go on with "x" or "y".
    // - The real update: 4 + (1 + 4 - 4) / 2 = 4.5.
    // - It is the only step remembered, so each planning update replays it, towards 1 plus the
    //   best of "x" and "y" in "b", still 4: 4.75, 4.875, then 4.9375.
    let dyna = DynaQ::new()
        .with_planning_steps(3)
        .with_learning_rate(0.5)
        .with_initial_value(4.0);
    let mut agent = dyna.agent().unwrap();
    agent.start("a", &["go"]).unwrap();
    agent.step(1.0, "b", &["x", "y"]).unwrap();
    assert_eq!(agent.table().value(&"a", &"go"), 4.9375);
    assert_eq!(agent.table().value(&"b", &"x"), 4.0);

    // An episode of one step that pays 2 and ends, learned with `learn`. Everything starts at
    // 0. The real update: 2 / 2 = 1. Then, from the reward alone, 1.5, 1.75 and 1.875.
    let mut once = OneStep {
        reward: 2.0,
        actions: vec![7],
    };
    let table = dyna
        .with_initial_value(0.0)
        .with_episodes(1)
        .learn(&mut once)
        .unwrap();
    assert_eq!(table.value(&(), &7), 1.875);
}

#[test]
fn a_cut_off_is_remembered_as_going_on_and_an_ending_is_not() {
    // A learning rate of a half, 2 planning steps, everything worth 3 to start with, and one
    // step that pays 1.
    // - Cut short in "b": 3 + (1 + 3 - 3) / 2 = 3.5, then towards 4 twice: 3.75, 3.875.
    // - Ended: 3 + (1 - 3) / 2 = 2, then towards 1 twice: 1.5, 1.25.
    let dyna = DynaQ::new()
        .with_planning_steps(2)
        .with_learning_rate(0.5)
        .with_initial_value(3.0);

    let mut cut = dyna.agent().unwrap();
    cut.start("a", &["go"]).unwrap();
    cut.truncate(1.0, &"b", &["go"]).unwrap();
    assert_eq!(cut.table().value(&"a", &"go"), 3.875);

    let mut ended = dyna.agent().unwrap();
    ended.start("a", &["go"]).unwrap();
    ended.terminate(1.0).unwrap();
    assert_eq!(ended.table().value(&"a", &"go"), 1.25);
}

#[test]
fn planning_carries_a_reward_back_within_one_episode() {
    // A learning rate of 1, a discount of 1: "a" leads to "b" for 1, and "b" ends for 2. After
    // the one episode, Q-learning has learned "a" from "b" while "b" was still worth 0: 1.
    // With 50 planning steps after the end, the step from "a" is replayed after "b" learned 2,
    // and "a" is worth 1 + 2 = 3.
    let play = |agent: &mut Agent<&str, &str>| {
        agent.start("a", &["go"]).unwrap();
        agent.step(1.0, "b", &["go"]).unwrap();
        agent.terminate(2.0).unwrap();
        agent.table().value(&"a", &"go")
    };
    let dyna = DynaQ::new().with_learning_rate(1.0);
    assert_eq!(
        play(&mut dyna.clone().with_planning_steps(0).agent().unwrap()),
        1.0
    );
    assert_eq!(
        play(&mut dyna.with_planning_steps(50).agent().unwrap()),
        3.0
    );
}

#[test]
fn it_reaches_the_values_value_iteration_works_out() {
    // On the cliff, after 200 episodes with 5 planning steps, every state and action along the
    // learned way is worth what value iteration works out, -13 from the start.
    let cliff = CliffWalking::new();
    let planned = ValueIteration::new().plan(&cliff).unwrap();
    let learned = DynaQ::new()
        .with_learning_rate(0.5)
        .with_episodes(200)
        .learn(&mut CliffWalking::new())
        .unwrap();

    let mut walk = CliffWalking::new();
    let mut state = walk.reset();
    let directions = walk.actions(&state);
    assert_eq!(
        planned.value(&state, planned.act(&state, &directions).unwrap()),
        -13.0
    );
    for _ in 0..13 {
        let directions = walk.actions(&state);
        let direction = *learned.act(&state, &directions).unwrap();
        let (ours, best) = (
            learned.value(&state, &direction),
            planned.value(&state, &direction),
        );
        assert!(
            (ours - best).abs() < 1e-9,
            "{state:?}: {ours} against {best}"
        );
        let step = walk.step(&direction);
        if step.end.is_some() {
            break;
        }
        state = step.state;
    }
    assert_eq!(
        evaluate(&learned, &mut CliffWalking::new(), 1)
            .unwrap()
            .mean_return,
        -13.0
    );
}

#[test]
fn on_slippery_ice_the_last_outcome_misleads_it() {
    // The lake where a step can slip sideways breaks the assumption that an action always leads
    // to the same place. Measured, after 10,000 episodes under a limit of 100: Q-learning's
    // policy reaches the goal 71% of the time (the best possible is about 74%). With 5 planning
    // steps the start is valued at nearly 1, and the policy never reaches the goal at all.
    let learn = |planning_steps| {
        DynaQ::new()
            .with_planning_steps(planning_steps)
            .learn(&mut TimeLimit::new(FrozenLake::new(), 100))
            .unwrap()
    };
    let play = |table: &QTable<_, _>| {
        let mut lake = TimeLimit::new(FrozenLake::new().with_seed(1), 100);
        evaluate(table, &mut lake, 1_000).unwrap().mean_return
    };
    let (none, five) = (learn(0), learn(5));
    assert!(play(&none) > 0.6);
    assert_eq!(play(&five), 0.0);
    let lake = FrozenLake::new();
    let start = lake.start();
    let directions = lake.actions(&start);
    let best = five.act(&start, &directions).unwrap();
    assert!(five.value(&start, best) > 0.99);
}

#[test]
fn the_same_seed_gives_the_same_table() {
    let learn = |seed| {
        let dyna = DynaQ::new().with_episodes(300).with_seed(seed);
        dyna.learn(&mut TimeLimit::new(WindyGridworld::new(), 50))
            .unwrap()
    };
    let model = WindyGridworld::new();
    assert_eq!(bits(&learn(4), &model), bits(&learn(4), &model));
    assert_ne!(bits(&learn(4), &model), bits(&learn(5), &model));
}

#[test]
fn settings_are_checked_when_learning_starts() {
    fn invalid(dyna: &DynaQ) -> &'static str {
        let names = [
            match dyna.learn(&mut CliffWalking::new()) {
                Err(ReinforcementError::InvalidParameter { name, .. }) => name,
                other => panic!("expected InvalidParameter, got {other:?}"),
            },
            match dyna.agent::<u8, u8>() {
                Err(ReinforcementError::InvalidParameter { name, .. }) => name,
                other => panic!("expected InvalidParameter, got {other:?}"),
            },
        ];
        assert_eq!(names[0], names[1]);
        names[0]
    }
    assert_eq!(
        invalid(&DynaQ::new().with_learning_rate(0.0)),
        "learning_rate"
    );
    assert_eq!(
        invalid(&DynaQ::new().with_learning_rate(1.5)),
        "learning_rate"
    );
    assert_eq!(invalid(&DynaQ::new().with_discount(-0.1)), "discount");
    assert_eq!(
        invalid(&DynaQ::new().with_epsilon(Schedule::InverseVisits)),
        "epsilon"
    );
    assert_eq!(invalid(&DynaQ::new().with_epsilon(1.5)), "epsilon");
    assert_eq!(
        invalid(&DynaQ::new().with_initial_value(f64::NAN)),
        "initial_value"
    );
    assert_eq!(invalid(&DynaQ::new().with_episodes(0)), "episodes");
    // Any number of planning steps is allowed, none included.
    assert!(
        DynaQ::new()
            .with_planning_steps(0)
            .agent::<u8, u8>()
            .is_ok()
    );
}

#[test]
fn driven_by_hand_it_learns_exactly_what_learn_does() {
    // Ending on its own on the cliff, and cut short in the wind, with schedules too.
    let plain = DynaQ::new().with_episodes(300);
    let scheduled = plain
        .clone()
        .with_seed(9)
        .with_discount(0.9)
        .with_planning_steps(12)
        .with_epsilon(Schedule::Linear {
            from: 0.5,
            to: 0.05,
            episodes: 200,
        })
        .with_learning_rate(Schedule::InverseVisits);
    for dyna in [plain, scheduled] {
        let model = CliffWalking::new();
        let learned = dyna.learn(&mut CliffWalking::new()).unwrap();
        let driven = by_hand(dyna.agent().unwrap(), &mut CliffWalking::new(), 300);
        assert_eq!(bits(&learned, &model), bits(&driven, &model));

        let windy = || TimeLimit::new(WindyGridworld::new(), 20);
        let model = WindyGridworld::new();
        let learned = dyna.learn(&mut windy()).unwrap();
        let driven = by_hand(dyna.agent().unwrap(), &mut windy(), 300);
        assert_eq!(bits(&learned, &model), bits(&driven, &model));
    }
}

#[test]
fn a_refused_call_changes_nothing() {
    // Two agents told the same episodes, one of them also told a reward that isn't finite and a
    // step with no actions, each refused. They choose the same actions and learn the same
    // values: the refused calls remembered nothing and drew no random numbers.
    let dyna = DynaQ::new().with_planning_steps(4).with_epsilon(0.3);
    let play = |misuse: bool| {
        let mut agent = dyna.agent::<u8, u8>().unwrap();
        let mut chosen = Vec::new();
        for episode in 0..20u8 {
            let mut action = agent.start(0, &[0, 1]).unwrap();
            for state in 1..4u8 {
                if misuse {
                    assert!(agent.step(f64::NAN, state, &[0, 1]).is_err());
                    assert!(agent.step(1.0, state, &[]).is_err());
                    assert!(agent.terminate(f64::INFINITY).is_err());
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
        (chosen, values)
    };
    assert_eq!(play(true), play(false));
}
