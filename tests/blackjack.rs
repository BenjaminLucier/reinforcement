//! The rules of `Blackjack` as seen from outside, and how well learned play does.

use reinforcement::environments::{Blackjack, Hand, Play};
use reinforcement::{End, Environment, Learn, Policy, QLearning, Sarsa, Schedule, evaluate};

/// Sticks on `self.0` or more, and hits below it.
struct StickFrom(u8);

impl Policy<Hand, Play> for StickFrom {
    fn act<'a>(&self, hand: &Hand, plays: &'a [Play]) -> Option<&'a Play> {
        let play = if hand.total >= self.0 {
            Play::Stick
        } else {
            Play::Hit
        };
        plays.iter().find(|&&listed| listed == play)
    }
}

/// How often `hit` is true of a freshly dealt hand, out of 60,000.
fn share(hit: impl Fn(Hand) -> bool) -> f64 {
    let mut table = Blackjack::new().with_seed(7);
    let hits = (0..60_000).filter(|_| hit(table.reset())).count();
    f64::from(u32::try_from(hits).unwrap()) / 60_000.0
}

/// The mean return of `policy` over 200,000 hands.
fn play(policy: &impl Policy<Hand, Play>) -> f64 {
    let mut table = Blackjack::new().with_seed(9);
    evaluate(policy, &mut table, 200_000).unwrap().mean_return
}

#[test]
fn a_hand_is_dealt_two_cards_and_shown_one_of_the_dealers() {
    let mut table = Blackjack::new().with_seed(1);
    for _ in 0..5_000 {
        let hand = table.reset();
        assert!((4..=21).contains(&hand.total), "{hand:?}");
        assert!((1..=10).contains(&hand.dealer), "{hand:?}");
        // Two cards with an ace counted 11 come to at least 12.
        assert!(!hand.usable_ace || hand.total >= 12, "{hand:?}");
        assert_eq!(table.actions(&hand), [Play::Hit, Play::Stick]);
    }
}

#[test]
fn the_cards_come_as_often_as_from_a_full_deck() {
    // Four cards in thirteen count ten, and one is an ace.
    let tens = share(|hand| hand.dealer == 10);
    assert!((tens - 4.0 / 13.0).abs() < 0.01, "tens {tens}");
    let aces = share(|hand| hand.dealer == 1);
    assert!((aces - 1.0 / 13.0).abs() < 0.01, "aces {aces}");
    // A natural is an ace and a ten-card, either way round.
    let naturals = share(|hand| hand.total == 21);
    assert!(
        (naturals - 8.0 / 169.0).abs() < 0.005,
        "naturals {naturals}"
    );
    // An ace in two cards: all but the twelve-in-thirteen squared without one.
    let usable = share(|hand| hand.usable_ace);
    assert!((usable - 25.0 / 169.0).abs() < 0.01, "usable {usable}");
}

#[test]
fn hitting_adds_a_card_and_going_over_twenty_one_loses() {
    let mut table = Blackjack::new().with_seed(2);
    let (mut bust, mut saved) = (0, 0);
    for _ in 0..5_000 {
        let mut hand = table.reset();
        loop {
            let step = table.step(&Play::Hit);
            assert_eq!(step.state.dealer, hand.dealer);
            if step.state.total > 21 {
                assert_eq!((step.reward, step.end), (-1.0, Some(End::Terminated)));
                assert!(!step.state.usable_ace);
                assert_eq!(table.actions(&step.state), Vec::<Play>::new());
                bust += 1;
                break;
            }
            assert_eq!((step.reward, step.end), (0.0, None));
            if step.state.total < hand.total {
                // Only an ace going from 11 to 1 can bring a total down.
                assert!(hand.usable_ace && !step.state.usable_ace);
                saved += 1;
            }
            hand = step.state;
        }
    }
    assert_eq!(bust, 5_000);
    assert!(saved > 100, "{saved} hands were saved by an ace");
}

#[test]
fn sticking_ends_the_hand_with_a_win_a_loss_or_a_draw() {
    let mut table = Blackjack::new().with_seed(3);
    let (mut wins, mut losses, mut draws) = (0, 0, 0);
    for _ in 0..5_000 {
        let hand = table.reset();
        let step = table.step(&Play::Stick);
        assert_eq!(step.end, Some(End::Terminated));
        assert_eq!(step.state, hand);
        match step.reward {
            1.0 => wins += 1,
            -1.0 => losses += 1,
            0.0 => draws += 1,
            reward => panic!("a hand was worth {reward}"),
        }
    }
    assert!(wins > 1_000 && losses > 1_000 && draws > 100);
}

#[test]
fn a_natural_wins_unless_the_dealer_has_one_too() {
    let mut table = Blackjack::new().with_seed(4);
    let (mut wins, mut draws) = (0, 0);
    for _ in 0..40_000 {
        if table.reset().total == 21 {
            match table.step(&Play::Stick).reward {
                1.0 => wins += 1,
                0.0 => draws += 1,
                reward => panic!("a natural was worth {reward}"),
            }
        }
    }
    // The dealer has a natural about one time in twenty.
    assert!(wins > 1_500, "{wins} wins");
    assert!(draws > 30 && draws < 200, "{draws} draws");
}

#[test]
fn the_same_seed_deals_the_same_hands() {
    let hands = |seed| {
        let mut table = Blackjack::new().with_seed(seed);
        (0..20)
            .map(|_| (table.reset(), table.step(&Play::Stick).reward))
            .collect::<Vec<_>>()
    };
    assert_eq!(hands(5), hands(5));
    assert_ne!(hands(5), hands(6));
}

#[test]
fn sticking_only_on_twenty_or_more_loses_about_a_third_of_a_stake_a_hand() {
    // The policy the book evaluates.
    let mut table = Blackjack::new().with_seed(9);
    let report = evaluate(&StickFrom(20), &mut table, 200_000).unwrap();
    println!("{report}");
    assert!((report.mean_return + 0.35).abs() < 0.02, "{report}");
}

#[test]
fn learned_play_does_better_than_any_fixed_total_to_stick_on() {
    // Each hand's value is the average of what hands like it came to.
    let sarsa = Sarsa::new()
        .with_learning_rate(Schedule::InverseVisits)
        .with_episodes(300_000);
    let q_learning = QLearning::new()
        .with_learning_rate(Schedule::InverseVisits)
        .with_episodes(300_000);
    let fixed = (12..=20)
        .map(|total| play(&StickFrom(total)))
        .fold(f64::NEG_INFINITY, f64::max);
    for (name, table) in [
        ("sarsa", sarsa.learn(&mut Blackjack::new()).unwrap()),
        (
            "q-learning",
            q_learning.learn(&mut Blackjack::new()).unwrap(),
        ),
    ] {
        let learned = play(&table);
        println!("{name} {learned:.4}, best fixed total {fixed:.4}");
        assert!(learned > fixed + 0.01, "{name} {learned} against {fixed}");
        assert!(learned > -0.06 && learned < -0.03, "{name} {learned}");
        // It has learned to stand on a hard 20 and to draw to a hard 11.
        for dealer in 1..=10 {
            let hand = |total| Hand {
                total,
                dealer,
                usable_ace: false,
            };
            let plays = [Play::Hit, Play::Stick];
            assert_eq!(table.act(&hand(20), &plays), Some(&Play::Stick), "{name}");
            assert_eq!(table.act(&hand(11), &plays), Some(&Play::Hit), "{name}");
        }
    }
}
