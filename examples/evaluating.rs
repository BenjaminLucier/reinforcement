//! Evaluating: how well a learned policy plays, against a rule of your own.
//! Run with `cargo run --example evaluating`.

use reinforcement::environments::{
    Blackjack, Cell, CliffWalking, Direction, Hand, Play, TicTacToe,
};
use reinforcement::{Evaluator, Learn, Policy, Sarsa, evaluate};

// ANCHOR: baseline
/// Takes the first free cell: a baseline to beat.
struct FirstFree;

impl<S> Policy<S, usize> for FirstFree {
    fn act<'a>(&self, _state: &S, actions: &'a [usize]) -> Option<&'a usize> {
        actions.first()
    }
}
// ANCHOR_END: baseline

fn main() -> reinforcement::Result<()> {
    // ANCHOR: evaluate
    let mut game = TicTacToe::new();
    let learned = Sarsa::new().with_episodes(20_000).learn(&mut game)?;

    let report = evaluate(&learned, &mut game, 10_000)?;
    let baseline = evaluate(&FirstFree, &mut game, 10_000)?;
    println!("learned:  {report}");
    println!("baseline: {baseline}");
    // ANCHOR_END: evaluate
    assert!(report.mean_return > 0.9);
    assert!(report.mean_return > baseline.mean_return + 0.2);
    assert_eq!(report.episodes, 10_000);
    assert!(report.standard_error < 0.01);

    // ANCHOR: luck
    // Blackjack is mostly luck, so a few hands say little.
    let few = evaluate(&StickOn(17), &mut Blackjack::new(), 100)?;
    let many = evaluate(&StickOn(17), &mut Blackjack::new(), 10_000)?;
    println!("100 hands:    {few}");
    println!("10,000 hands: {many}");
    // ANCHOR_END: luck
    // A hundred times the hands, a tenth of the standard error, give or take.
    let ratio = few.standard_error / many.standard_error;
    assert!((8.0..12.0).contains(&ratio));

    // ANCHOR: loop
    // Going up from the start reaches the top row and stays there: the goal is never reached.
    let mut cliff = CliffWalking::new();
    let capped = evaluate(&Upward, &mut cliff, 1)?;
    let sooner = Evaluator::new()
        .with_max_steps(100)
        .evaluate(&Upward, &mut cliff, 1)?;
    println!("default cap: {capped}");
    println!("cap of 100:  {sooner}");
    // ANCHOR_END: loop
    assert_eq!((capped.truncated, capped.mean_length), (1, 10_000.0));
    assert_eq!((sooner.truncated, sooner.mean_return), (1, -100.0));
    Ok(())
}

/// Always goes up.
struct Upward;

impl Policy<Cell, Direction> for Upward {
    fn act<'a>(&self, _cell: &Cell, moves: &'a [Direction]) -> Option<&'a Direction> {
        moves.iter().find(|&&direction| direction == Direction::Up)
    }
}

// ANCHOR: stick_on
/// Sticks on this total or more, and hits below it, as the dealer does at 17.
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
// ANCHOR_END: stick_on
