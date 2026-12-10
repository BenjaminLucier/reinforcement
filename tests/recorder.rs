//! What `Recorder` records of the episodes played through it, and the learning curve it gives.

mod common;

use common::{Corridor, Endless, First, Move, Scripted};
use reinforcement::environments::{CliffWalking, Direction, Episode, Recorder, TimeLimit};
use reinforcement::{End, Environment, Learn, Model, QLearning, Sarsa, evaluate};

/// The return, length and end of each episode recorded.
fn summary(episodes: &[Episode]) -> Vec<(f64, usize, Option<End>)> {
    episodes
        .iter()
        .map(|episode| (episode.total, episode.length, episode.end))
        .collect()
}

#[test]
fn an_episode_is_recorded_on_the_step_that_ends_it() {
    // Three steps right reach the exit of a corridor of four.
    let mut corridor = Recorder::new(Corridor::new(4));
    corridor.reset();
    corridor.step(&Move::Right);
    corridor.step(&Move::Left);
    corridor.step(&Move::Right);
    corridor.step(&Move::Right);
    assert_eq!(corridor.episodes(), []);
    corridor.step(&Move::Right);
    assert_eq!(
        summary(corridor.episodes()),
        [(-5.0, 5, Some(End::Terminated))]
    );
}

#[test]
fn each_episode_has_its_own_return_and_length() {
    let episodes = vec![vec![1.0, 2.0], vec![-3.0], vec![0.5, 0.5, 0.5]];
    let mut scripted = Recorder::new(Scripted::new(episodes));
    evaluate(&First, &mut scripted, 4).unwrap();
    let ended = Some(End::Terminated);
    assert_eq!(
        summary(scripted.episodes()),
        [
            (3.0, 2, ended),
            (-3.0, 1, ended),
            (1.5, 3, ended),
            (3.0, 2, ended)
        ]
    );
}

#[test]
fn a_reset_before_the_end_records_what_was_played_with_no_end() {
    let mut corridor = Recorder::new(Corridor::new(4));
    corridor.reset();
    corridor.step(&Move::Right);
    corridor.step(&Move::Right);
    corridor.reset();
    assert_eq!(summary(corridor.episodes()), [(-2.0, 2, None)]);

    // Another reset with nothing played since records nothing more.
    corridor.reset();
    assert_eq!(corridor.episodes().len(), 1);
}

#[test]
fn steps_before_the_first_reset_make_an_episode_too() {
    let mut endless = Recorder::new(Endless);
    endless.step(&());
    endless.step(&());
    endless.reset();
    assert_eq!(summary(endless.episodes()), [(2.0, 2, None)]);
}

#[test]
fn clear_forgets_what_was_recorded_but_not_the_episode_being_played() {
    let mut corridor = Recorder::new(Corridor::new(3));
    corridor.reset();
    corridor.step(&Move::Right);
    corridor.step(&Move::Right);
    corridor.reset();
    corridor.step(&Move::Right);
    corridor.clear();
    assert_eq!(corridor.episodes(), []);

    corridor.step(&Move::Right);
    assert_eq!(
        summary(corridor.episodes()),
        [(-2.0, 2, Some(End::Terminated))]
    );
}

#[test]
fn outside_a_time_limit_it_records_the_episodes_cut_short() {
    let mut endless = Recorder::new(TimeLimit::new(Endless, 3));
    evaluate(&First, &mut endless, 2).unwrap();
    let cut = Some(End::Truncated);
    assert_eq!(summary(endless.episodes()), [(3.0, 3, cut), (3.0, 3, cut)]);
}

#[test]
fn inside_a_time_limit_it_records_an_episode_cut_short_at_the_next_reset() {
    let mut endless = TimeLimit::new(Recorder::new(Endless), 3);
    evaluate(&First, &mut endless, 2).unwrap();
    let recorder = endless.into_inner();
    // The second is still being played, as far as the recorder knows.
    assert_eq!(summary(recorder.episodes()), [(3.0, 3, None)]);
}

#[test]
fn window_means_average_each_run_of_episodes_and_drop_a_short_last_one() {
    let episodes = [1.0, 3.0, 5.0, 7.0, 9.0, 100.0].map(|reward| vec![reward]);
    let mut scripted = Recorder::new(Scripted::new(episodes.to_vec()));
    evaluate(&First, &mut scripted, 6).unwrap();
    assert_eq!(scripted.window_means(1), [1.0, 3.0, 5.0, 7.0, 9.0, 100.0]);
    assert_eq!(scripted.window_means(2), [2.0, 6.0, 54.5]);
    assert_eq!(scripted.window_means(4), [4.0]);
    assert_eq!(scripted.window_means(7), Vec::<f64>::new());
}

#[test]
#[should_panic(expected = "at least one episode")]
fn a_window_of_no_episodes_panics() {
    let _ = Recorder::new(Endless).window_means(0);
}

#[test]
fn the_environment_can_be_reached_and_taken_back_out() {
    let mut corridor = Recorder::new(Corridor::new(7));
    assert_eq!(corridor.environment().length, 7);
    corridor.environment_mut().length = 5;
    // Steps on the environment itself aren't recorded.
    corridor.environment_mut().step(&Move::Right);
    corridor.reset();
    assert_eq!(corridor.episodes(), []);
    assert_eq!(corridor.into_inner().length, 5);
}

#[test]
fn it_has_the_rules_of_the_environment_it_records() {
    let cliff = CliffWalking::new();
    let recorded = Recorder::new(CliffWalking::new());
    assert_eq!(recorded.states(), cliff.states());
    for state in cliff.states() {
        assert_eq!(recorded.actions(&state), cliff.actions(&state));
        for action in cliff.actions(&state) {
            assert_eq!(
                recorded.transitions(&state, &action),
                cliff.transitions(&state, &action)
            );
        }
    }
}

#[test]
fn recording_changes_nothing_about_what_is_learned() {
    let q_learning = QLearning::new().with_episodes(300).with_seed(7);
    let plain = q_learning.learn(&mut CliffWalking::new()).unwrap();
    let mut recorded = Recorder::new(CliffWalking::new());
    let through = q_learning.learn(&mut recorded).unwrap();
    assert_eq!(recorded.episodes().len(), 300);

    assert_eq!(plain.n_states(), through.n_states());
    for state in CliffWalking::new().states() {
        for action in Direction::ALL {
            assert_eq!(
                plain.value(&state, &action).to_bits(),
                through.value(&state, &action).to_bits()
            );
        }
    }
}

#[test]
fn sarsa_on_the_cliff_gives_a_learning_curve_that_rises() {
    let mut cliff = Recorder::new(CliffWalking::new());
    Sarsa::new()
        .with_learning_rate(0.5)
        .with_episodes(500)
        .learn(&mut cliff)
        .unwrap();
    let curve = cliff.window_means(50);
    println!("{curve:?}");
    assert_eq!(curve.len(), 10);
    // Early on it wanders and falls off the cliff. Later it walks the safe way, 17 steps or
    // a few more, with a fall now and then from its random moves.
    let late = &curve[5..];
    assert!(late.iter().all(|&mean| mean > curve[0] + 50.0), "{curve:?}");
    assert!(late.iter().all(|&mean| mean > -40.0), "{curve:?}");
}
