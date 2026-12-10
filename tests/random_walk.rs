//! The rules of `RandomWalk`, and how close the values learned on it come to the true ones.

use reinforcement::environments::RandomWalk;
use reinforcement::{End, Environment, ExpectedSarsa, Learn, QLearning, Sarsa, Schedule, Step};

/// Walks one episode and returns every step.
fn episode(walk: &mut RandomWalk) -> Vec<Step<usize>> {
    walk.reset();
    let mut steps = Vec::new();
    loop {
        let step = walk.step(&());
        steps.push(step);
        if step.end.is_some() {
            return steps;
        }
    }
}

#[test]
fn it_starts_in_the_middle() {
    assert_eq!(RandomWalk::new().reset(), 3);
    assert_eq!(RandomWalk::default().n_states(), 5);
    assert_eq!(RandomWalk::new().with_states(19).reset(), 10);
    assert_eq!(RandomWalk::new().with_states(1).reset(), 1);
    // With an even number, the one left of the middle.
    assert_eq!(RandomWalk::new().with_states(4).reset(), 2);
}

#[test]
fn there_is_one_action_and_none_at_either_end() {
    let walk = RandomWalk::new();
    for state in 1..=5 {
        assert_eq!(walk.actions(&state), vec![()]);
    }
    assert_eq!(walk.actions(&0), Vec::<()>::new());
    assert_eq!(walk.actions(&6), Vec::<()>::new());
}

#[test]
fn each_step_moves_one_state_and_only_the_right_end_pays() {
    let mut walk = RandomWalk::new().with_seed(5);
    for _ in 0..200 {
        let steps = episode(&mut walk);
        let mut before = 3;
        for step in &steps {
            assert_eq!(step.state.abs_diff(before), 1);
            before = step.state;
        }
        let last = steps.last().unwrap();
        assert_eq!(last.end, Some(End::Terminated));
        assert!(last.state == 0 || last.state == 6);
        assert_eq!(last.reward, if last.state == 6 { 1.0 } else { 0.0 });
        assert!(
            steps[..steps.len() - 1]
                .iter()
                .all(|step| step.reward == 0.0)
        );
        assert!(
            steps[..steps.len() - 1]
                .iter()
                .all(|step| step.end.is_none())
        );
    }
}

#[test]
fn it_ends_on_either_side_about_as_often() {
    let mut walk = RandomWalk::new().with_seed(1);
    let right = (0..2_000)
        .filter(|_| episode(&mut walk).last().unwrap().state == 6)
        .count();
    assert!((900..=1_100).contains(&right), "{right} of 2000");
}

#[test]
fn the_left_end_can_be_worth_something_else() {
    let mut walk = RandomWalk::new().with_left_reward(-1.0).with_seed(2);
    let (mut left, mut right) = (0, 0);
    for _ in 0..100 {
        let last = *episode(&mut walk).last().unwrap();
        if last.state == 0 {
            assert_eq!(last.reward, -1.0);
            left += 1;
        } else {
            assert_eq!(last.reward, 1.0);
            right += 1;
        }
    }
    assert!(left > 0 && right > 0);
}

#[test]
fn the_same_seed_gives_the_same_walks() {
    let walks = |seed| {
        let mut walk = RandomWalk::new().with_seed(seed);
        (0..5).map(|_| episode(&mut walk)).collect::<Vec<_>>()
    };
    assert_eq!(walks(3), walks(3));
    assert_ne!(walks(3), walks(4));
}

#[test]
fn the_true_values_rise_evenly_from_one_end_to_the_other() {
    let walk = RandomWalk::new();
    let values: Vec<f64> = (1..=5).map(|state| walk.value(state)).collect();
    for (state, value) in (1..=5).zip(&values) {
        assert!((value - f64::from(state) / 6.0).abs() < 1e-12);
    }
    assert_eq!(walk.value(0), 0.0);
    assert_eq!(walk.value(6), 0.0);
    assert_eq!(walk.value(60), 0.0);

    let long = RandomWalk::new().with_states(19).with_left_reward(-1.0);
    assert!((long.value(1) + 0.9).abs() < 1e-12);
    assert!(long.value(10).abs() < 1e-12);
    assert!((long.value(19) - 0.9).abs() < 1e-12);
}

#[test]
#[should_panic(expected = "at least one state")]
fn a_walk_with_no_states_panics() {
    let _ = RandomWalk::new().with_states(0);
}

#[test]
fn the_values_learned_come_close_to_the_true_ones() {
    // With one action the three methods are the same thing: each learns what a state is worth.
    let rate = Schedule::Linear {
        from: 0.1,
        to: 0.002,
        episodes: 8_000,
    };
    let sarsa = Sarsa::new().with_learning_rate(rate);
    let q_learning = QLearning::new().with_learning_rate(rate);
    let expected = ExpectedSarsa::new().with_learning_rate(rate);
    let truth = RandomWalk::new();
    for (name, table) in [
        ("sarsa", sarsa.learn(&mut RandomWalk::new()).unwrap()),
        (
            "q-learning",
            q_learning.learn(&mut RandomWalk::new()).unwrap(),
        ),
        (
            "expected sarsa",
            expected.learn(&mut RandomWalk::new()).unwrap(),
        ),
    ] {
        for state in 1..=5 {
            let (learned, real) = (table.value(&state, &()), truth.value(state));
            println!("{name} state {state}: {learned:.3} against {real:.3}");
            assert!(
                (learned - real).abs() < 0.03,
                "{name} state {state}: {learned}"
            );
        }
    }
}

#[test]
fn the_long_walk_is_learned_too() {
    let mut walk = RandomWalk::new().with_states(19).with_left_reward(-1.0);
    let rate = Schedule::Linear {
        from: 0.2,
        to: 0.005,
        episodes: 8_000,
    };
    let table = Sarsa::new().with_learning_rate(rate).learn(&mut walk);
    let table = table.unwrap();
    for state in 1..=19 {
        let (learned, real) = (table.value(&state, &()), walk.value(state));
        assert!(
            (learned - real).abs() < 0.08,
            "state {state}: {learned} against {real}"
        );
    }
}
