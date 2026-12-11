//! Monte Carlo on blackjack, and what a time limit does to it.
//! Run with `cargo run --example monte_carlo`.

use reinforcement::environments::{Blackjack, Hand, Play, TimeLimit};
use reinforcement::{Environment, Learn, MonteCarlo, Policy, Sarsa, Step, evaluate};

fn main() -> reinforcement::Result<()> {
    // ANCHOR: blackjack
    let learned = MonteCarlo::new()
        .with_episodes(100_000)
        .learn(&mut Blackjack::new())?;

    // Played on other hands than it learned from, against sticking on 17 as the dealer does.
    let report = evaluate(&learned, &mut Blackjack::new().with_seed(1), 100_000)?;
    let dealer = evaluate(&StickOn(17), &mut Blackjack::new().with_seed(1), 100_000)?;
    println!("learned:     {report}");
    println!("stick on 17: {dealer}");
    // ANCHOR_END: blackjack
    // The dealer keeps an edge, but the learned play loses less than the dealer's own rule.
    assert!(report.mean_return < 0.0);
    assert!(report.mean_return > dealer.mean_return);

    // ANCHOR: truncated
    // Worth 1 a step for ever, with a discount of a half: the state is worth 2.
    let mut endless = TimeLimit::new(Endless, 5);
    let monte_carlo = MonteCarlo::new().with_discount(0.5).learn(&mut endless)?;
    let sarsa = Sarsa::new().with_discount(0.5).learn(&mut endless)?;
    println!(
        "Monte Carlo {}, Sarsa {:.6}",
        monte_carlo.value(&(), &()),
        sarsa.value(&(), &())
    );
    // ANCHOR_END: truncated
    // Monte Carlo learns the five rewards it saw, 1 + 1/2 + 1/4 + 1/8 + 1/16; Sarsa learns 2.
    assert_eq!(monte_carlo.value(&(), &()), 1.9375);
    assert!((sarsa.value(&(), &()) - 2.0).abs() < 1e-9);
    Ok(())
}

/// Sticks on this total or more, and hits below it.
struct StickOn(u8);

impl Policy<Hand, Play> for StickOn {
    fn act<'a>(&self, hand: &Hand, plays: &'a [Play]) -> Option<&'a Play> {
        let wanted = if hand.total >= self.0 {
            Play::Stick
        } else {
            Play::Hit
        };
        plays.iter().find(|&&play| play == wanted)
    }
}

/// One state and one action, worth 1 a step, for ever.
struct Endless;

impl Environment for Endless {
    type State = ();
    type Action = ();

    fn reset(&mut self) {}

    fn actions(&self, _state: &()) -> Vec<()> {
        vec![()]
    }

    fn step(&mut self, _action: &()) -> Step<()> {
        Step {
            state: (),
            reward: 1.0,
            end: None,
        }
    }
}
