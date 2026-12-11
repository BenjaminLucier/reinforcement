//! Bandits: three ways of choosing an arm, on arms that pay 1 with different chances.
//! Run with `cargo run --example bandits`.

use reinforcement::bandits::{Bandit, BernoulliArms, EpsilonGreedy, ThompsonSampling, Ucb1};

// ANCHOR: run
/// Pulls `pulls` times, as `bandit` chooses, and returns the regret: what was lost against
/// always pulling the best arm, on average.
fn regret(bandit: &mut dyn Bandit, pulls: usize) -> reinforcement::Result<f64> {
    let mut arms = BernoulliArms::new(vec![0.2, 0.5, 0.7]).with_seed(1);
    let mut regret = 0.0;
    for _ in 0..pulls {
        let arm = bandit.select();
        bandit.update(arm, arms.pull(arm))?;
        regret += arms.regret(arm);
    }
    Ok(regret)
}
// ANCHOR_END: run

fn main() -> reinforcement::Result<()> {
    // ANCHOR: compare
    let mut epsilon_greedy = EpsilonGreedy::new(3).with_seed(1);
    let mut ucb1 = Ucb1::new(3);
    let mut thompson = ThompsonSampling::new(3).with_seed(1);
    let regrets = [
        regret(&mut epsilon_greedy, 1_000)?,
        regret(&mut ucb1, 1_000)?,
        regret(&mut thompson, 1_000)?,
    ];
    println!("regret over 1,000 pulls: {regrets:.1?}");
    println!(
        "Thompson sampling pulled the best arm {} times",
        thompson.pulls(2)
    );
    // ANCHOR_END: compare
    // Pulling at random would lose 0.233 a pull, 233 in all. All three lose far less, and in
    // this run Thompson sampling least.
    assert!(regrets.iter().all(|&regret| regret < 150.0));
    assert!(regrets[2] < regrets[1] && regrets[1] < regrets[0]);
    for bandit in [&epsilon_greedy as &dyn Bandit, &ucb1, &thompson] {
        assert_eq!(bandit.best(), 2);
    }
    assert!(thompson.pulls(2) > 950);

    // ANCHOR: logged
    // Updates need not follow selects: learn from rewards logged before.
    let mut bandit = Ucb1::new(2);
    bandit.update(1, 1.0)?;
    bandit.update(0, 0.0)?;
    assert_eq!(bandit.best(), 1);
    // ANCHOR_END: logged
    Ok(())
}
