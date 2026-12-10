//! What `SarsaLambda` and `QLambda` check, learn and return, by `learn` and driven a step at a
//! time.

mod common;

use std::hash::Hash;

use common::{Corridor, Endless};
use reinforcement::environments::{
    Cell, CliffWalking, Direction, FrozenLake, RandomWalk, Recorder, Taxi, TimeLimit,
    WindyGridworld,
};
use reinforcement::{
    Agent, End, Environment, Learn, Model, Plan, Policy, QLambda, QLearning, QTable,
    ReinforcementError, Sarsa, SarsaLambda, Schedule, ValueIteration, evaluate,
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

/// What an agent learns in an environment.
type Table<E> = QTable<<E as Environment>::State, <E as Environment>::Action>;

/// A turn `play` gives a test to misuse the agent, and the error it got, if any.
type Misuse = dyn Fn(&mut Agent<u8, u8>) -> Option<ReinforcementError>;

/// Drives `ours` and `theirs` through the same episodes of one environment, checking at every
/// call that they ask for the same action. Returns both tables.
fn in_step<E>(
    mut ours: Agent<E::State, E::Action>,
    mut theirs: Agent<E::State, E::Action>,
    environment: &mut E,
    episodes: usize,
) -> (Table<E>, Table<E>)
where
    E: Environment,
    E::State: Clone + Eq + Hash,
    E::Action: Clone + Eq + Hash + std::fmt::Debug,
{
    for _ in 0..episodes {
        let state = environment.reset();
        let actions = environment.actions(&state);
        let mut action = ours.start(state.clone(), &actions).unwrap();
        assert_eq!(theirs.start(state, &actions).unwrap(), action);
        loop {
            let step = environment.step(&action);
            let actions = environment.actions(&step.state);
            match step.end {
                Some(End::Terminated) => {
                    ours.terminate(step.reward).unwrap();
                    theirs.terminate(step.reward).unwrap();
                    break;
                }
                Some(End::Truncated) => {
                    ours.truncate(step.reward, &step.state, &actions).unwrap();
                    theirs.truncate(step.reward, &step.state, &actions).unwrap();
                    break;
                }
                None => {
                    action = ours
                        .step(step.reward, step.state.clone(), &actions)
                        .unwrap();
                    let other = theirs.step(step.reward, step.state, &actions).unwrap();
                    assert_eq!(other, action);
                }
            }
        }
    }
    (ours.into_table(), theirs.into_table())
}

/// The settings tried against `Sarsa` and `QLearning`: a number, or by visits with an epsilon
/// schedule and a discount.
fn settings() -> [(Schedule, Schedule, f64); 2] {
    [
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
    ]
}

#[test]
fn a_lambda_of_0_is_sarsa_and_q_learning_bit_for_bit() {
    // Cut short or not, by visits or not, replacing or accumulating.
    for (rate, epsilon, discount) in settings() {
        for accumulating in [false, true] {
            let sarsa_lambda = SarsaLambda::new()
                .with_lambda(0.0)
                .with_accumulating_traces(accumulating)
                .with_learning_rate(rate)
                .with_epsilon(epsilon)
                .with_discount(discount)
                .with_episodes(500)
                .with_seed(3);
            let q_lambda = QLambda::new()
                .with_lambda(0.0)
                .with_accumulating_traces(accumulating)
                .with_learning_rate(rate)
                .with_epsilon(epsilon)
                .with_discount(discount)
                .with_episodes(500)
                .with_seed(3);
            let sarsa = Sarsa::new()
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
            let case = format!("{rate:?} accumulating {accumulating}");

            let cliff = || TimeLimit::new(CliffWalking::new(), 30);
            let model = CliffWalking::new();
            let ours = sarsa_lambda.learn(&mut cliff()).unwrap();
            let theirs = sarsa.learn(&mut cliff()).unwrap();
            assert!(ours.value(&CliffWalking::START, &Direction::Up) != 0.0);
            assert_eq!(bits(&ours, &model), bits(&theirs, &model), "cliff {case}");
            let ours = q_lambda.learn(&mut cliff()).unwrap();
            let theirs = q_learning.learn(&mut cliff()).unwrap();
            assert_eq!(bits(&ours, &model), bits(&theirs, &model), "cliff {case}");

            let windy = || TimeLimit::new(WindyGridworld::new(), 50);
            let model = WindyGridworld::new();
            let ours = sarsa_lambda.learn(&mut windy()).unwrap();
            let theirs = sarsa.learn(&mut windy()).unwrap();
            assert_eq!(bits(&ours, &model), bits(&theirs, &model), "windy {case}");
            let ours = q_lambda.learn(&mut windy()).unwrap();
            let theirs = q_learning.learn(&mut windy()).unwrap();
            assert_eq!(bits(&ours, &model), bits(&theirs, &model), "windy {case}");

            let taxi = || TimeLimit::new(Taxi::new(), 200);
            let model = Taxi::new();
            let ours = sarsa_lambda.learn(&mut taxi()).unwrap();
            let theirs = sarsa.learn(&mut taxi()).unwrap();
            assert_eq!(bits(&ours, &model), bits(&theirs, &model), "taxi {case}");
            let ours = q_lambda.learn(&mut taxi()).unwrap();
            let theirs = q_learning.learn(&mut taxi()).unwrap();
            assert_eq!(bits(&ours, &model), bits(&theirs, &model), "taxi {case}");
        }
    }
}

#[test]
fn a_lambda_of_0_is_the_sarsa_and_q_learning_agent_bit_for_bit() {
    // The same actions asked for at every call and the same table, through the wind cut short
    // and across the slippery lake, where the environment draws its own random numbers.
    for (rate, epsilon, discount) in settings() {
        for accumulating in [false, true] {
            let sarsa_lambda = SarsaLambda::new()
                .with_lambda(0.0)
                .with_accumulating_traces(accumulating)
                .with_learning_rate(rate)
                .with_epsilon(epsilon)
                .with_discount(discount)
                .with_seed(5);
            let q_lambda = QLambda::new()
                .with_lambda(0.0)
                .with_accumulating_traces(accumulating)
                .with_learning_rate(rate)
                .with_epsilon(epsilon)
                .with_discount(discount)
                .with_seed(5);
            let sarsa = Sarsa::new()
                .with_learning_rate(rate)
                .with_epsilon(epsilon)
                .with_discount(discount)
                .with_seed(5);
            let q_learning = QLearning::new()
                .with_learning_rate(rate)
                .with_epsilon(epsilon)
                .with_discount(discount)
                .with_seed(5);

            let mut windy = TimeLimit::new(WindyGridworld::new(), 30);
            let model = WindyGridworld::new();
            let pair = (sarsa_lambda.agent().unwrap(), sarsa.agent().unwrap());
            let (ours, theirs) = in_step(pair.0, pair.1, &mut windy, 200);
            assert_eq!(bits(&ours, &model), bits(&theirs, &model));
            let pair = (q_lambda.agent().unwrap(), q_learning.agent().unwrap());
            let (ours, theirs) = in_step(pair.0, pair.1, &mut windy, 200);
            assert_eq!(bits(&ours, &model), bits(&theirs, &model));

            let lake = || TimeLimit::new(FrozenLake::new().with_seed(2), 20);
            let model = FrozenLake::new();
            let pair = (sarsa_lambda.agent().unwrap(), sarsa.agent().unwrap());
            let (ours, theirs) = in_step(pair.0, pair.1, &mut lake(), 300);
            assert_eq!(bits(&ours, &model), bits(&theirs, &model));
            let pair = (q_lambda.agent().unwrap(), q_learning.agent().unwrap());
            let (ours, theirs) = in_step(pair.0, pair.1, &mut lake(), 300);
            assert_eq!(bits(&ours, &model), bits(&theirs, &model));
        }
    }
}

/// From "a" to "b" to "c" for nothing, then out for 1: three steps then a reward, with one
/// action. Returns the values of "a", "b" and "c".
fn chain(mut agent: Agent<&'static str, &'static str>) -> [f64; 3] {
    agent.start("a", &["go"]).unwrap();
    agent.step(0.0, "b", &["go"]).unwrap();
    agent.step(0.0, "c", &["go"]).unwrap();
    agent.terminate(1.0).unwrap();
    ["a", "b", "c"].map(|state| agent.table().value(&state, &"go"))
}

#[test]
fn a_reward_reaches_the_earlier_steps_in_one_episode() {
    // A learning rate of a half, a discount of 1 and a lambda of a half: each step halves every
    // trace. Everything starts at 0, so the two steps that pay nothing have an error of 0 and
    // move nothing; they only lay down traces. When the ending pays 1:
    // - the traces are "a" 1/4, "b" 1/2 and "c" 1, and the error is 1 - 0 = 1;
    // - "a" moves by 1/2 * 1 * 1/4 = 0.125, "b" by 0.25 and "c" by 0.5.
    // One-step SARSA and Q-learning move only "c".
    let sarsa_lambda = SarsaLambda::new().with_lambda(0.5).with_learning_rate(0.5);
    let q_lambda = QLambda::new().with_lambda(0.5).with_learning_rate(0.5);
    assert_eq!(chain(sarsa_lambda.agent().unwrap()), [0.125, 0.25, 0.5]);
    // With one action every action is the best, so Watkins's never cuts.
    assert_eq!(chain(q_lambda.agent().unwrap()), [0.125, 0.25, 0.5]);
    let sarsa = Sarsa::new().with_learning_rate(0.5);
    assert_eq!(chain(sarsa.agent().unwrap()), [0.0, 0.0, 0.5]);
    let q_learning = QLearning::new().with_learning_rate(0.5);
    assert_eq!(chain(q_learning.agent().unwrap()), [0.0, 0.0, 0.5]);

    // A lambda of 1 leaves the traces at 1: every step moves half way to the 1.
    assert_eq!(
        chain(sarsa_lambda.with_lambda(1.0).agent().unwrap()),
        [0.5, 0.5, 0.5]
    );
}

#[test]
fn replacing_and_accumulating_traces_differ_when_a_step_comes_back() {
    // From "a" to "b" and back to "a" for nothing, then out for 1, with the settings above.
    // - The first step leaves "a" at 1, halved to 1/2.
    // - The second leaves "b" at 1, and both are halved: "a" 1/4, "b" 1/2.
    // - The ending takes "go" in "a" again. Replacing sets its trace to 1, accumulating to
    //   1 + 1/4. The error is 1, so "a" moves by 1/2 * 1 or 1/2 * 5/4, and "b" by 1/4.
    for (accumulating, a) in [(false, 0.5), (true, 0.625)] {
        let learners = [
            SarsaLambda::new()
                .with_lambda(0.5)
                .with_learning_rate(0.5)
                .with_accumulating_traces(accumulating)
                .agent()
                .unwrap(),
            QLambda::new()
                .with_lambda(0.5)
                .with_learning_rate(0.5)
                .with_accumulating_traces(accumulating)
                .agent()
                .unwrap(),
        ];
        for mut agent in learners {
            agent.start("a", &["go"]).unwrap();
            agent.step(0.0, "b", &["go"]).unwrap();
            agent.step(0.0, "a", &["go"]).unwrap();
            agent.terminate(1.0).unwrap();
            assert_eq!(agent.table().value(&"a", &"go"), a, "{accumulating}");
            assert_eq!(agent.table().value(&"b", &"go"), 0.25, "{accumulating}");
        }
    }
}

#[test]
fn q_lambda_learns_from_the_best_value_ahead() {
    // A learning rate of a half, a discount of 1, a lambda of 1 and no exploring. "b" has two
    // actions; "high" was worth 2 from an earlier episode, and "low" 0.
    // - The step from "a" to "b": the error is 0 + 2 - 0 = 2, so "a" moves to 1. "high" is
    //   chosen, the best, so the trace of "a" stays at 1.
    // - "high" ends it for 4: the error is 4 - 2 = 2, so "high" moves to 3 and "a" to 2.
    let mut agent = QLambda::new()
        .with_lambda(1.0)
        .with_learning_rate(0.5)
        .with_epsilon(0.0)
        .agent()
        .unwrap();
    // Half way from 0 to 4.
    agent.start("b", &["high"]).unwrap();
    agent.terminate(4.0).unwrap();
    assert_eq!(agent.table().value(&"b", &"high"), 2.0);

    assert_eq!(agent.start("a", &["go"]).unwrap(), "go");
    assert_eq!(agent.step(0.0, "b", &["low", "high"]).unwrap(), "high");
    assert_eq!(agent.table().value(&"a", &"go"), 1.0);
    agent.terminate(4.0).unwrap();
    assert_eq!(agent.table().value(&"b", &"high"), 3.0);
    assert_eq!(agent.table().value(&"a", &"go"), 2.0);
    assert_eq!(agent.table().value(&"b", &"low"), 0.0);
}

#[test]
fn after_an_exploring_action_q_lambda_gives_the_earlier_steps_no_credit() {
    // Always exploring, so the action in "b" is drawn at random. "b" is first taught that
    // "good" pays 1 and "bad" nothing. Then each episode goes from "a" to "b" and ends with -4
    // after "bad" or 3 after "good". With a lambda of 1 and a discount of 1:
    // - after "good", one of the best, the trace of "a" is still 1 and it moves by the rate
    //   times the error, as "good" does;
    // - after "bad", an exploring action, the trace of "a" was cut, and it doesn't move at
    //   all, while SARSA(lambda), which learns the values of exploring, moves it.
    let learn = |watkins: bool| {
        if watkins {
            QLambda::new()
                .with_lambda(1.0)
                .with_learning_rate(0.5)
                .with_epsilon(1.0)
                .agent()
                .unwrap()
        } else {
            SarsaLambda::new()
                .with_lambda(1.0)
                .with_learning_rate(0.5)
                .with_epsilon(1.0)
                .agent()
                .unwrap()
        }
    };
    for watkins in [true, false] {
        let mut agent = learn(watkins);
        for _ in 0..20 {
            let action = agent.start("b", &["good", "bad"]).unwrap();
            agent
                .terminate(if action == "good" { 1.0 } else { 0.0 })
                .unwrap();
        }
        let (mut credited, mut cut) = (0, 0);
        for _ in 0..40 {
            agent.start("a", &["go"]).unwrap();
            let action = agent.step(0.0, "b", &["good", "bad"]).unwrap();
            let table = agent.table();
            let (before, ahead) = (table.value(&"a", &"go"), table.value(&"b", &action));
            let greedy = ahead >= table.value(&"b", &"good").max(table.value(&"b", &"bad"));
            let reward = if action == "good" { 3.0 } else { -4.0 };
            agent.terminate(reward).unwrap();
            let after = agent.table().value(&"a", &"go");
            if watkins && !greedy {
                assert_eq!(after, before, "no credit after exploring");
                cut += 1;
            } else {
                assert_eq!(after, before + 0.5 * (reward - ahead));
                credited += 1;
            }
        }
        assert!(credited > 0, "{watkins}");
        assert!(!watkins || cut > 0);
    }
}

#[test]
fn a_cut_off_learns_from_where_it_stopped_and_an_ending_does_not() {
    // A learning rate of 1, a lambda of 1 and everything worth 3 to start with. A step from
    // "here" pays 1. Cut short in "there": 1 + 3. Ended: 1 alone.
    let learners = |initial: f64| {
        [
            SarsaLambda::new()
                .with_lambda(1.0)
                .with_learning_rate(1.0)
                .with_initial_value(initial)
                .agent()
                .unwrap(),
            QLambda::new()
                .with_lambda(1.0)
                .with_learning_rate(1.0)
                .with_initial_value(initial)
                .agent()
                .unwrap(),
        ]
    };
    for mut agent in learners(3.0) {
        agent.start("here", &["go"]).unwrap();
        agent.truncate(1.0, &"there", &["go"]).unwrap();
        assert_eq!(agent.table().value(&"here", &"go"), 4.0);
        assert!(!agent.is_in_episode());
        assert_eq!(agent.episodes(), 1);
    }
    for mut agent in learners(3.0) {
        agent.start("here", &["go"]).unwrap();
        agent.terminate(1.0).unwrap();
        assert_eq!(agent.table().value(&"here", &"go"), 1.0);
    }
}

#[test]
fn a_time_limit_leaves_the_values_alone() {
    // A reward of 1 a step for ever and a discount of a half: worth 2. Cut off after five
    // steps, both still learn 2, with the traces of the steps before the cut.
    for accumulating in [false, true] {
        let sarsa_lambda = SarsaLambda::new()
            .with_discount(0.5)
            .with_accumulating_traces(accumulating)
            .with_episodes(2_000);
        let q_lambda = QLambda::new()
            .with_discount(0.5)
            .with_accumulating_traces(accumulating)
            .with_episodes(2_000);
        let ours = sarsa_lambda.learn(&mut TimeLimit::new(Endless, 5)).unwrap();
        assert!((ours.value(&(), &()) - 2.0).abs() < 1e-9, "{ours:?}");
        let ours = q_lambda.learn(&mut TimeLimit::new(Endless, 5)).unwrap();
        assert!((ours.value(&(), &()) - 2.0).abs() < 1e-9, "{ours:?}");
    }
}

#[test]
fn traces_are_cleared_between_episodes() {
    // A lambda of 1 and a discount of 1, so a trace never fades within an episode. "a" ends an
    // episode, by an ending or a cut-off; the next episode's reward must not reach it.
    for cut in [false, true] {
        let learners = [
            SarsaLambda::new()
                .with_lambda(1.0)
                .with_learning_rate(0.5)
                .agent()
                .unwrap(),
            QLambda::new()
                .with_lambda(1.0)
                .with_learning_rate(0.5)
                .agent()
                .unwrap(),
        ];
        for mut agent in learners {
            agent.start("a", &["go"]).unwrap();
            if cut {
                agent.truncate(0.0, &"x", &["go"]).unwrap();
            } else {
                agent.terminate(0.0).unwrap();
            }
            agent.start("b", &["go"]).unwrap();
            agent.terminate(1.0).unwrap();
            assert_eq!(agent.table().value(&"a", &"go"), 0.0);
            assert_eq!(agent.table().value(&"b", &"go"), 0.5);
        }
    }
}

#[test]
fn into_table_drops_the_traces_and_the_last_action() {
    let mut agent = SarsaLambda::new()
        .with_lambda(1.0)
        .with_learning_rate(0.5)
        .agent()
        .unwrap();
    agent.start("a", &["go"]).unwrap();
    agent.step(0.0, "b", &["go"]).unwrap();
    let table = agent.into_table();
    assert_eq!(table.value(&"a", &"go"), 0.0);
    assert_eq!(table.value(&"b", &"go"), 0.0);
}

/// The wind under a limit of 1,000: the return of the policy `learner` learns there, and how
/// many steps learning took.
fn windy<L>(learner: &L) -> (f64, usize)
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
    let mut playing = TimeLimit::new(WindyGridworld::new(), 1_000);
    (
        evaluate(&policy, &mut playing, 1).unwrap().mean_return,
        steps,
    )
}

#[test]
fn traces_find_the_way_through_the_wind_in_fewer_episodes_and_steps() {
    // 30 episodes, a learning rate of a half, seeds 0 to 9. Measured, with a lambda of 0 the
    // policy never reaches the goal and learning takes 3,441 to 3,926 steps (SARSA) and 3,244
    // to 3,453 (Q-learning). With 0.9 and replacing traces, SARSA(lambda) reaches it on every
    // seed after 2,135 to 2,746 steps, and Q(lambda) on 9 of 10 after 1,941 to 3,092.
    let (mut sarsa_steps, mut q_steps) = ([0; 2], [0; 2]);
    let (mut sarsa_goals, mut q_goals) = ([0; 2], [0; 2]);
    for seed in 0..10 {
        for (at, lambda) in [0.0, 0.9].into_iter().enumerate() {
            let sarsa_lambda = SarsaLambda::new()
                .with_lambda(lambda)
                .with_learning_rate(0.5)
                .with_episodes(30)
                .with_seed(seed);
            let q_lambda = QLambda::new()
                .with_lambda(lambda)
                .with_learning_rate(0.5)
                .with_episodes(30)
                .with_seed(seed);
            let (sarsa_return, steps) = windy(&sarsa_lambda);
            sarsa_steps[at] += steps;
            sarsa_goals[at] += usize::from(sarsa_return > -1_000.0);
            let (q_return, steps) = windy(&q_lambda);
            q_steps[at] += steps;
            q_goals[at] += usize::from(q_return > -1_000.0);
        }
    }
    println!("SARSA(lambda) steps {sarsa_steps:?} goals {sarsa_goals:?}");
    println!("Q(lambda) steps {q_steps:?} goals {q_goals:?}");
    assert_eq!((sarsa_goals[0], q_goals[0]), (0, 0));
    assert!(sarsa_goals[1] >= 8 && q_goals[1] >= 8);
    // In all, about two thirds of the steps: 0.64 and 0.69 measured.
    assert!(sarsa_steps[1] * 4 < sarsa_steps[0] * 3, "{sarsa_steps:?}");
    assert!(q_steps[1] * 4 < q_steps[0] * 3, "{q_steps:?}");
}

/// The root mean square error of the values SARSA(lambda) learns on the 19-state walk after 10
/// episodes with a learning rate of 0.2, averaged over 100 walks.
fn walk_error(lambda: f64) -> f64 {
    let mut total = 0.0;
    for seed in 0..100 {
        let mut walk = RandomWalk::new()
            .with_states(19)
            .with_left_reward(-1.0)
            .with_seed(seed);
        let learner = SarsaLambda::new()
            .with_lambda(lambda)
            .with_learning_rate(0.2)
            .with_episodes(10);
        let table = learner.learn(&mut walk).unwrap();
        let squares: f64 = (1..=19)
            .map(|state| (table.value(&state, &()) - walk.value(state)).powi(2))
            .sum();
        total += (squares / 19.0).sqrt();
    }
    total / 100.0
}

#[test]
fn on_the_long_walk_traces_learn_faster_than_one_step() {
    // Measured: 0.41 with a lambda of 0, as one-step SARSA, 0.35 with 0.4, 0.24 with 0.8, 0.21
    // with 0.9, and back up to 0.29 with 1.
    let errors = [0.0, 0.4, 0.8, 0.9, 1.0].map(walk_error);
    println!("{errors:?}");
    let [none, some, more, most, all] = errors;
    assert!(some < none, "{errors:?}");
    assert!(more < some, "{errors:?}");
    assert!(most < none * 0.6, "{errors:?}");
    assert!(most < all, "{errors:?}");
}

#[test]
fn they_reach_the_values_value_iteration_works_out() {
    // Through the wind, with a learning rate of a half, Q(lambda) learns the values of the best
    // way, the 15 steps value iteration works out, to within rounding. SARSA(lambda) does too
    // once it has stopped exploring.
    let windy = WindyGridworld::new();
    let planned = ValueIteration::new().plan(&windy).unwrap();
    let exploring = Schedule::Linear {
        from: 0.1,
        to: 0.0,
        episodes: 250,
    };
    let learned = [
        QLambda::new()
            .with_learning_rate(0.5)
            .with_episodes(2_000)
            .learn(&mut TimeLimit::new(WindyGridworld::new(), 500))
            .unwrap(),
        QLambda::new()
            .with_lambda(0.5)
            .with_learning_rate(0.5)
            .with_episodes(500)
            .learn(&mut TimeLimit::new(WindyGridworld::new(), 500))
            .unwrap(),
        SarsaLambda::new()
            .with_lambda(0.5)
            .with_learning_rate(0.5)
            .with_epsilon(exploring)
            .with_episodes(500)
            .learn(&mut TimeLimit::new(WindyGridworld::new(), 500))
            .unwrap(),
    ];
    for (index, table) in learned.into_iter().enumerate() {
        let mut walk = WindyGridworld::new();
        let mut state = walk.reset();
        let directions = walk.actions(&state);
        let start = planned.value(&state, planned.act(&state, &directions).unwrap());
        assert_eq!(start, -15.0);
        for _ in 0..15 {
            let directions = walk.actions(&state);
            let direction = *table.act(&state, &directions).unwrap();
            let best = planned.value(&state, planned.act(&state, &directions).unwrap());
            let ours = table.value(&state, &direction);
            assert!(
                (ours - best).abs() < 1e-9,
                "{index} {state:?}: {ours} against {best}"
            );
            state = walk.step(&direction).state;
        }
        assert_eq!(state, WindyGridworld::GOAL, "{index}");
    }
}

#[test]
fn on_the_cliff_the_penalties_spread_by_traces_can_keep_it_off_the_edge() {
    // Measured: with a learning rate of a half and the default epsilon, after 2,000 episodes
    // Q-learning values the start at -13, the way along the edge. Q(lambda) with 0.9 values it
    // at -17 and goes along the top row: early on, while untried moves into the cliff still
    // look best, a fall's -100 is passed back by the traces to the moves before it, and the
    // states near the edge, seldom met once it keeps away, are seldom put right.
    let start = |table: &QTable<_, _>| {
        let directions = CliffWalking::new().actions(&CliffWalking::START);
        let best = table.act(&CliffWalking::START, &directions).unwrap();
        table.value(&CliffWalking::START, best)
    };
    let q_learning = QLearning::new()
        .with_learning_rate(0.5)
        .with_episodes(2_000);
    let q_lambda = QLambda::new().with_learning_rate(0.5).with_episodes(2_000);
    let ours = q_lambda.learn(&mut CliffWalking::new()).unwrap();
    let theirs = q_learning.learn(&mut CliffWalking::new()).unwrap();
    assert!((start(&theirs) + 13.0).abs() < 1e-9, "{}", start(&theirs));
    assert!((start(&ours) + 17.0).abs() < 1e-9, "{}", start(&ours));
}

#[test]
fn driven_by_hand_it_learns_exactly_what_learn_does() {
    let settings = [
        (Schedule::Constant(0.3), false),
        (Schedule::InverseVisits, true),
    ];
    for (rate, accumulating) in settings {
        let sarsa_lambda = SarsaLambda::new()
            .with_learning_rate(rate)
            .with_accumulating_traces(accumulating)
            .with_discount(0.9)
            .with_episodes(300)
            .with_seed(4);
        let q_lambda = QLambda::new()
            .with_learning_rate(rate)
            .with_accumulating_traces(accumulating)
            .with_discount(0.9)
            .with_episodes(300)
            .with_seed(4);
        let cliff = || TimeLimit::new(CliffWalking::new(), 40);
        let model = CliffWalking::new();
        let ours = by_hand(sarsa_lambda.agent().unwrap(), &mut cliff(), 300);
        let theirs = sarsa_lambda.learn(&mut cliff()).unwrap();
        assert_eq!(ours.n_states(), theirs.n_states());
        assert_eq!(bits(&ours, &model), bits(&theirs, &model));
        let ours = by_hand(q_lambda.agent().unwrap(), &mut cliff(), 300);
        let theirs = q_lambda.learn(&mut cliff()).unwrap();
        assert_eq!(bits(&ours, &model), bits(&theirs, &model));
    }
}

#[test]
fn the_same_seed_gives_the_same_table() {
    let windy = || TimeLimit::new(WindyGridworld::new(), 200);
    let model = WindyGridworld::new();
    let learn = |seed| {
        let sarsa_lambda = SarsaLambda::new().with_episodes(100).with_seed(seed);
        let q_lambda = QLambda::new().with_episodes(100).with_seed(seed);
        (
            bits(&sarsa_lambda.learn(&mut windy()).unwrap(), &model),
            bits(&q_lambda.learn(&mut windy()).unwrap(), &model),
        )
    };
    assert_eq!(learn(3), learn(3));
    assert_ne!(learn(3), learn(4));
}

/// The name of the setting `learn` and `agent` both refuse.
fn invalid<L>(
    learner: &L,
    agent: Result<Agent<u8, common::Move>, ReinforcementError>,
) -> &'static str
where
    L: Learn<Corridor, Learned = QTable<u8, common::Move>>,
{
    let name = |result: Result<(), ReinforcementError>| match result {
        Err(ReinforcementError::InvalidParameter { name, .. }) => name,
        other => panic!("expected InvalidParameter, got {other:?}"),
    };
    let from_learn = name(learner.learn(&mut Corridor::new(3)).map(|_| ()));
    let from_agent = name(agent.map(|_| ()));
    assert_eq!(from_learn, from_agent);
    from_learn
}

#[test]
fn settings_out_of_range_are_refused() {
    let sarsa = |learner: SarsaLambda| invalid(&learner, learner.agent());
    let q = |learner: QLambda| invalid(&learner, learner.agent());
    for lambda in [-0.1, 1.1, f64::NAN] {
        assert_eq!(sarsa(SarsaLambda::new().with_lambda(lambda)), "lambda");
        assert_eq!(q(QLambda::new().with_lambda(lambda)), "lambda");
    }
    // The other settings are checked first, as `Sarsa` checks them.
    let both_bad = SarsaLambda::new().with_lambda(2.0).with_learning_rate(0.0);
    assert_eq!(sarsa(both_bad), "learning_rate");
    assert_eq!(sarsa(SarsaLambda::new().with_discount(1.1)), "discount");
    assert_eq!(
        q(QLambda::new().with_epsilon(Schedule::InverseVisits)),
        "epsilon"
    );
    assert_eq!(
        q(QLambda::new().with_initial_value(f64::INFINITY)),
        "initial_value"
    );
    assert_eq!(sarsa(SarsaLambda::new().with_episodes(0)), "episodes");
    // Both ends are allowed.
    for lambda in [0.0, 1.0] {
        let sarsa_lambda = SarsaLambda::new().with_lambda(lambda).with_episodes(5);
        assert!(sarsa_lambda.learn(&mut Corridor::new(3)).is_ok());
        let q_lambda = QLambda::new().with_lambda(lambda).with_episodes(5);
        assert!(q_lambda.learn(&mut Corridor::new(3)).is_ok());
    }
}

/// A run of episodes told to `agent`, some ended and some cut short, with a lambda of 0.9 so
/// traces carry across steps. Before each call `misuse` gets a turn. Returns the first error it
/// gave, the actions taken, the values learned, as bits, and the episodes ended.
fn play(
    agent: &mut Agent<u8, u8>,
    misuse: &Misuse,
) -> (Option<ReinforcementError>, Vec<u8>, Vec<u64>, usize) {
    let mut error = None;
    let mut actions = Vec::new();
    for episode in 0..30_u8 {
        error = error.or_else(|| misuse(agent));
        actions.push(agent.start(episode % 3, &[0, 1, 2]).unwrap());
        for step in 0..episode % 5 {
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

#[test]
fn a_refused_call_changes_nothing() {
    // By visits, so a refused call that counted a visit would show, and exploring, so one that
    // drew a random number would.
    let agents = || -> [Agent<u8, u8>; 2] {
        [
            SarsaLambda::new()
                .with_epsilon(0.3)
                .with_learning_rate(Schedule::InverseVisits)
                .with_accumulating_traces(true)
                .agent()
                .unwrap(),
            QLambda::new()
                .with_epsilon(0.3)
                .with_learning_rate(Schedule::InverseVisits)
                .agent()
                .unwrap(),
        ]
    };
    let misuses: [&Misuse; 3] = [
        &|agent| {
            if agent.is_in_episode() {
                agent.step(f64::NAN, 0, &[0, 1]).err()
            } else {
                agent.terminate(1.0).err()
            }
        },
        &|agent| {
            if agent.is_in_episode() {
                agent.truncate(1.0, &0, &[]).err()
            } else {
                None
            }
        },
        &|agent| {
            if agent.is_in_episode() {
                agent.start(0, &[0]).err()
            } else {
                agent.step(1.0, 0, &[0]).err()
            }
        },
    ];
    for learner in 0..2 {
        let expected = play(&mut agents()[learner].clone(), &|_| None);
        for misuse in misuses {
            let got = play(&mut agents()[learner].clone(), misuse);
            assert!(got.0.is_some());
            assert_eq!(
                (&got.1, &got.2, got.3),
                (&expected.1, &expected.2, expected.3)
            );
        }
    }
}
