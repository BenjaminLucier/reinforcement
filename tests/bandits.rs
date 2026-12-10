//! How the bandits choose arms, learn from rewards, and do on arms that pay at random.

use reinforcement::bandits::{Bandit, BernoulliArms, EpsilonGreedy, ThompsonSampling, Ucb1};
use reinforcement::{ReinforcementError, Schedule};

/// Updates `bandit` with each `(arm, reward)` in turn.
fn tell(bandit: &mut impl Bandit, rewards: &[(usize, f64)]) {
    for &(arm, reward) in rewards {
        bandit.update(arm, reward).unwrap();
    }
}

/// How often each arm is selected in `selects` selects, with no updates.
fn counts(bandit: &mut impl Bandit, selects: usize) -> Vec<usize> {
    let mut counts = vec![0; bandit.arms()];
    for _ in 0..selects {
        counts[bandit.select()] += 1;
    }
    counts
}

#[test]
fn ucb1_pulls_every_arm_once_and_then_the_arm_the_formula_says() {
    let mut bandit = Ucb1::new(2);
    assert_eq!(bandit.select(), 0);
    bandit.update(0, 1.0).unwrap();
    assert_eq!(bandit.select(), 1);
    bandit.update(1, 0.0).unwrap();

    // t = 2. Arm 0: 1 + sqrt(2) * sqrt(ln 2 / 1) = 1 + 1.177 = 2.177. Arm 1: 0 + 1.177.
    assert_eq!(bandit.select(), 0);
    bandit.update(0, 0.0).unwrap();
    // t = 3, ln 3 = 1.0986. Arm 0, mean 1/2 from 2 pulls: 0.5 + sqrt(2) * sqrt(0.549) = 1.548.
    // Arm 1, mean 0 from 1 pull: sqrt(2) * sqrt(1.0986) = 1.482. Still arm 0.
    assert_eq!(bandit.select(), 0);
    bandit.update(0, 0.0).unwrap();
    // t = 4, ln 4 = 1.386. Arm 0, mean 1/3 from 3 pulls: 0.333 + sqrt(2) * sqrt(0.462) = 1.294.
    // Arm 1: sqrt(2) * sqrt(1.386) = 1.665. Now arm 1.
    assert_eq!(bandit.select(), 1);

    let bound = |mean: f64, pulls: f64| mean + 2f64.sqrt() * (4f64.ln() / pulls).sqrt();
    assert!(bound(1.0 / 3.0, 3.0) < bound(0.0, 1.0));
}

#[test]
fn ucb1_selects_the_same_arm_until_it_is_updated() {
    let mut bandit = Ucb1::new(3);
    assert_eq!(counts(&mut bandit, 10), [10, 0, 0]);
}

#[test]
fn a_higher_exploration_constant_pulls_the_worse_arm_more() {
    let worse_pulls = |exploration| {
        let mut bandit = Ucb1::new(2).with_exploration(exploration);
        tell(&mut bandit, &[(0, 0.6), (1, 0.4)]);
        // Rewards fixed at the arms' means, so only the bound decides.
        for _ in 0..1_000 {
            let arm = bandit.select();
            bandit.update(arm, [0.6, 0.4][arm]).unwrap();
        }
        bandit.pulls(1)
    };
    assert_eq!(worse_pulls(0.0), 1);
    assert!(worse_pulls(0.5) < worse_pulls(2.0));
}

#[test]
fn epsilon_0_is_greedy() {
    let mut bandit = EpsilonGreedy::new(3).with_epsilon(0.0);
    tell(&mut bandit, &[(0, 0.2), (1, 0.9), (2, 0.5)]);
    assert_eq!(counts(&mut bandit, 1_000), [0, 1_000, 0]);
}

#[test]
fn greedy_ties_are_settled_at_random() {
    let mut bandit = EpsilonGreedy::new(4).with_epsilon(0.0);
    tell(&mut bandit, &[(1, 1.0), (3, 1.0), (0, 0.5)]);
    let counts = counts(&mut bandit, 10_000);
    assert_eq!(counts[0] + counts[2], 0);
    assert!((4_700..5_300).contains(&counts[1]), "{counts:?}");
}

#[test]
fn epsilon_1_is_uniform() {
    let mut bandit = EpsilonGreedy::new(4).with_epsilon(1.0).with_seed(3);
    tell(&mut bandit, &[(0, 10.0)]);
    for count in counts(&mut bandit, 40_000) {
        // The standard deviation of each count is about 87.
        assert!((9_600..10_400).contains(&count), "{count}");
    }
}

#[test]
fn an_epsilon_schedule_counts_selects() {
    // Random for the first 1,000 selects, then greedy.
    let falling = Schedule::Linear {
        from: 1.0,
        to: 0.0,
        episodes: 1_000,
    };
    let mut bandit = EpsilonGreedy::new(2).with_epsilon(falling);
    tell(&mut bandit, &[(0, 1.0), (1, 0.0)]);
    let early = counts(&mut bandit, 1_000);
    assert!(early[1] > 100, "{early:?}");
    assert_eq!(counts(&mut bandit, 1_000), [1_000, 0]);
}

#[test]
fn means_and_pulls_follow_scripted_updates() {
    let mut greedy = EpsilonGreedy::new(3);
    let mut ucb = Ucb1::new(3);
    let script = [(0, 1.0), (0, 2.0), (0, 6.0), (2, -4.0)];
    tell(&mut greedy, &script);
    tell(&mut ucb, &script);
    for bandit in [&greedy as &dyn Bandit, &ucb] {
        assert_eq!(bandit.mean(0), 3.0);
        assert_eq!(bandit.mean(1), 0.0);
        assert_eq!(bandit.mean(2), -4.0);
        assert_eq!(
            (bandit.pulls(0), bandit.pulls(1), bandit.pulls(2)),
            (3, 0, 1)
        );
        // Arm 1 was never pulled, so it can't be the best, though its 0 beats arm 2's -4.
        assert_eq!(bandit.best(), 0);
    }
}

#[test]
fn a_constant_step_size_weights_recent_rewards() {
    let mut bandit = EpsilonGreedy::new(1).with_step_size(0.5);
    // 0 -> 2 -> 1 -> 3.5: each reward moves the mean half way to it.
    let mut means = Vec::new();
    for reward in [4.0, 0.0, 6.0] {
        bandit.update(0, reward).unwrap();
        means.push(bandit.mean(0));
    }
    assert_eq!(means, [2.0, 1.0, 3.5]);

    // From an initial value of 8 with a step of 0.25: 8 -> 6 -> 4.5.
    let mut hopeful = EpsilonGreedy::new(1)
        .with_step_size(0.25)
        .with_initial_value(8.0);
    tell(&mut hopeful, &[(0, 0.0), (0, 0.0)]);
    assert_eq!(hopeful.mean(0), 4.5);
}

#[test]
fn a_step_size_follows_an_arm_that_drifts() {
    // Arm 0 pays 1 for 500 pulls, then 0. A plain average still says a half; a step of 0.1
    // has followed it down.
    let drifted = |bandit: EpsilonGreedy| {
        let mut bandit = bandit;
        for pull in 0..1_000 {
            bandit
                .update(0, if pull < 500 { 1.0 } else { 0.0 })
                .unwrap();
        }
        bandit.mean(0)
    };
    assert_eq!(drifted(EpsilonGreedy::new(1)), 0.5);
    assert!(drifted(EpsilonGreedy::new(1).with_step_size(0.1)) < 1e-9);
}

#[test]
fn thompson_sampling_counts_successes_and_failures() {
    let mut bandit = ThompsonSampling::new(2);
    tell(&mut bandit, &[(0, 1.0), (0, 1.0), (0, 0.0), (1, 0.5)]);
    assert_eq!(bandit.posterior(0), (3.0, 2.0));
    assert_eq!(bandit.posterior(1), (1.5, 1.5));
    assert_eq!(bandit.mean(0), 0.6);
    assert_eq!(bandit.pulls(0), 3);

    let mut sceptical = ThompsonSampling::new(1).with_prior(0.5, 4.5);
    tell(&mut sceptical, &[(0, 1.0)]);
    assert_eq!(sceptical.posterior(0), (1.5, 4.5));
    assert_eq!(sceptical.mean(0), 0.25);
}

#[test]
fn thompson_sampling_almost_always_picks_an_arm_far_better_than_the_rest() {
    let mut bandit = ThompsonSampling::new(3).with_seed(11);
    for _ in 0..100 {
        tell(&mut bandit, &[(0, 0.0), (1, 1.0), (2, 0.0)]);
    }
    // Beta(101, 1) against Beta(1, 101): they never overlap in practice.
    assert_eq!(counts(&mut bandit, 1_000), [0, 1_000, 0]);

    let mut close = ThompsonSampling::new(2).with_seed(11);
    for _ in 0..20 {
        tell(
            &mut close,
            &[(0, 1.0), (0, 0.0), (1, 1.0), (1, 1.0), (1, 0.0)],
        );
    }
    let counts = counts(&mut close, 1_000);
    assert!(counts[1] > 900, "{counts:?}");
}

#[test]
fn a_prior_below_1_still_works() {
    let mut arms = BernoulliArms::new(vec![0.3, 0.6]).with_seed(1);
    let mut bandit = ThompsonSampling::new(2).with_prior(0.2, 0.2).with_seed(1);
    for _ in 0..2_000 {
        let arm = bandit.select();
        bandit.update(arm, arms.pull(arm)).unwrap();
    }
    assert!(bandit.pulls(1) > 1_800);
}

/// Runs `bandit` on `chances` for `horizon` pulls and gives the regret per pull and the share
/// of pulls of the best arm.
fn run(mut bandit: impl Bandit, chances: &[f64], seed: u64, horizon: u32) -> (f64, f64) {
    let mut arms = BernoulliArms::new(chances.to_vec()).with_seed(seed);
    let (mut regret, mut best) = (0.0, 0);
    for _ in 0..horizon {
        let arm = bandit.select();
        bandit.update(arm, arms.pull(arm)).unwrap();
        regret += arms.regret(arm);
        best += u32::from(arms.regret(arm) == 0.0);
    }
    (
        regret / f64::from(horizon),
        f64::from(best) / f64::from(horizon),
    )
}

/// The regret per pull and the share of pulls of the best arm for each algorithm, averaged
/// over 10 seeds: epsilon-greedy, UCB1, Thompson sampling.
fn measure(chances: &[f64], horizon: u32) -> [(f64, f64); 3] {
    let mut totals = [(0.0, 0.0); 3];
    let seeds = 10_u32;
    for seed in (0..seeds).map(u64::from) {
        let n = chances.len();
        let results = [
            run(
                EpsilonGreedy::new(n).with_seed(seed),
                chances,
                seed,
                horizon,
            ),
            run(Ucb1::new(n), chances, seed, horizon),
            run(
                ThompsonSampling::new(n).with_seed(seed),
                chances,
                seed,
                horizon,
            ),
        ];
        for (total, result) in totals.iter_mut().zip(results) {
            total.0 += result.0 / f64::from(seeds);
            total.1 += result.1 / f64::from(seeds);
        }
    }
    totals
}

#[test]
fn each_bandit_finds_the_best_of_arms_that_pay_at_random() {
    let names = ["epsilon-greedy", "UCB1", "Thompson sampling"];
    for (chances, share) in [(&[0.2, 0.5, 0.7][..], 0.8), (&[0.45, 0.55][..], 0.8)] {
        let short = measure(chances, 1_000);
        let long = measure(chances, 10_000);
        for (name, (short, long)) in names.iter().zip(short.into_iter().zip(long)) {
            println!(
                "{chances:?} {name}: regret per pull {:.4} over 1,000, {:.4} over 10,000; \
                 best arm {:.3} of pulls over 10,000",
                short.0, long.0, long.1
            );
            assert!(long.1 > share, "{name} on {chances:?}: best arm {}", long.1);
            assert!(long.0 < short.0, "{name} on {chances:?}");
        }
    }
}

#[test]
fn the_same_seed_gives_the_same_arms() {
    let arms = |seed| {
        let mut chances = BernoulliArms::new(vec![0.3, 0.5, 0.6]).with_seed(seed);
        let mut greedy = EpsilonGreedy::new(3).with_epsilon(0.3).with_seed(seed);
        let mut thompson = ThompsonSampling::new(3).with_seed(seed);
        let mut pulled = Vec::new();
        for _ in 0..300 {
            for bandit in [&mut greedy as &mut dyn Bandit, &mut thompson] {
                let arm = bandit.select();
                bandit.update(arm, chances.pull(arm)).unwrap();
                pulled.push(arm);
            }
        }
        pulled
    };
    assert_eq!(arms(5), arms(5));
    assert_ne!(arms(5), arms(6));
}

#[test]
fn updates_need_not_follow_selects() {
    let mut bandits: Vec<Box<dyn Bandit>> = vec![
        Box::new(EpsilonGreedy::new(3)),
        Box::new(Ucb1::new(3)),
        Box::new(ThompsonSampling::new(3)),
    ];
    for bandit in &mut bandits {
        // Several selects, as for pulls run side by side, then their rewards.
        let selected: Vec<usize> = (0..5).map(|_| bandit.select()).collect();
        for &arm in &selected {
            bandit.update(arm, 0.0).unwrap();
        }
        // An arm it may never have selected, from a log.
        bandit.update(2, 1.0).unwrap();
        bandit.update(2, 1.0).unwrap();
        let pulls: usize = (0..3).map(|arm| bandit.pulls(arm)).sum();
        assert_eq!(pulls, 7);
        assert_eq!(bandit.best(), 2);
    }
}

#[test]
fn bad_arms_and_rewards_are_refused() {
    let mut bandits: Vec<Box<dyn Bandit>> = vec![
        Box::new(EpsilonGreedy::new(2)),
        Box::new(Ucb1::new(2)),
        Box::new(ThompsonSampling::new(2)),
    ];
    for bandit in &mut bandits {
        assert!(matches!(
            bandit.update(2, 0.5),
            Err(ReinforcementError::InvalidParameter { name: "arm", .. })
        ));
        for reward in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                bandit.update(0, reward),
                Err(ReinforcementError::NonFiniteReward { .. })
            ));
        }
        // Nothing was learned from them.
        assert_eq!(bandit.pulls(0), 0);
    }

    let mut thompson = ThompsonSampling::new(2);
    for reward in [-0.1, 1.5] {
        assert!(matches!(
            thompson.update(0, reward),
            Err(ReinforcementError::InvalidParameter { name: "reward", .. })
        ));
    }
    assert_eq!(thompson.posterior(0), (1.0, 1.0));
    // Others take any finite reward.
    assert!(Ucb1::new(1).update(0, -7.5).is_ok());
}

#[test]
#[should_panic(expected = "at least one arm")]
fn no_arms_panics() {
    let _ = Ucb1::new(0);
}

#[test]
#[should_panic(expected = "invalid epsilon")]
fn an_epsilon_out_of_range_panics() {
    let _ = EpsilonGreedy::new(2).with_epsilon(1.5);
}

#[test]
#[should_panic(expected = "invalid epsilon")]
fn an_epsilon_by_visits_panics() {
    let _ = EpsilonGreedy::new(2).with_epsilon(Schedule::InverseVisits);
}

#[test]
#[should_panic(expected = "invalid step_size")]
fn a_step_size_of_0_panics() {
    let _ = EpsilonGreedy::new(2).with_step_size(0.0);
}

#[test]
#[should_panic(expected = "invalid prior")]
fn a_prior_of_0_panics() {
    let _ = ThompsonSampling::new(2).with_prior(0.0, 1.0);
}

#[test]
#[should_panic(expected = "invalid exploration")]
fn a_negative_exploration_constant_panics() {
    let _ = Ucb1::new(2).with_exploration(-1.0);
}
