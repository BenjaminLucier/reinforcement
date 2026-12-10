use crate::random::Random;
use crate::{End, Environment, Step};

/// What the player of a [`Blackjack`] hand knows when deciding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Hand {
    /// What the player's cards add up to, with an ace counted as 11 if that doesn't go over
    /// 21: from 4 to 21, or more once bust.
    pub total: u8,
    /// The dealer's card that shows: 1 for an ace, 10 for a ten or a face card.
    pub dealer: u8,
    /// Whether the player holds an ace counted as 11, which a further card can turn back
    /// into a 1 rather than going bust.
    pub usable_ace: bool,
}

/// What the player of a [`Blackjack`] hand can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Play {
    /// Take another card.
    Hit,
    /// Take no more, and let the dealer play.
    Stick,
}

/// One hand of blackjack against a dealer.
///
/// The player and the dealer each get two cards, and one of the dealer's shows. The player
/// takes cards until they stick or go over 21, which loses. Then the dealer takes cards until
/// they reach 17 or more. Going over 21 loses, and otherwise the higher total wins. A win is
/// worth 1, a loss -1 and a draw 0.
///
/// Cards come from a deck that never runs out: each is as likely as any other, whatever has
/// been dealt. An ace counts 11 unless that would go over 21, and then 1. Face cards count 10.
/// A natural, 21 in the first two cards, beats anything but the dealer's natural.
///
/// The state is the [`Hand`]: the player's total, the dealer's showing card, and whether the
/// player has an ace that still counts 11. That is 200-odd states, each reached by chance, so
/// it takes many hands to learn from.
///
/// ```
/// use reinforcement::environments::{Blackjack, Play};
/// use reinforcement::Environment;
///
/// let mut table = Blackjack::new();
/// let hand = table.reset();
/// assert!((4..=21).contains(&hand.total));
/// assert!((1..=10).contains(&hand.dealer));
/// assert_eq!(table.actions(&hand), [Play::Hit, Play::Stick]);
/// ```
///
/// From Sutton and Barto, *Reinforcement Learning: An Introduction*, Example 5.1.
#[derive(Debug, Clone)]
pub struct Blackjack {
    player: Vec<u8>,
    dealer: Vec<u8>,
    random: Random,
}

impl Blackjack {
    /// A table with a seed of 0.
    pub fn new() -> Self {
        Self {
            player: Vec::new(),
            dealer: Vec::new(),
            random: Random::new(0),
        }
    }

    /// The seed of the cards. The same seed deals the same cards for the same plays, hand
    /// after hand from the first.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.random = Random::new(seed);
        self
    }

    /// A card: 1 for an ace, 2 to 9, or 10 for a ten, jack, queen or king.
    fn card(&mut self) -> u8 {
        match self.random.below(13) {
            0 => 1,
            1 => 2,
            2 => 3,
            3 => 4,
            4 => 5,
            5 => 6,
            6 => 7,
            7 => 8,
            8 => 9,
            _ => 10,
        }
    }

    fn hand(&self) -> Hand {
        let (total, usable_ace) = total(&self.player);
        Hand {
            total,
            dealer: self.dealer.first().copied().unwrap_or(1),
            usable_ace,
        }
    }
}

impl Default for Blackjack {
    fn default() -> Self {
        Self::new()
    }
}

/// What `cards` add up to, and whether an ace among them counts 11.
fn total(cards: &[u8]) -> (u8, bool) {
    let sum: u8 = cards.iter().sum();
    if cards.contains(&1) && sum <= 11 {
        (sum + 10, true)
    } else {
        (sum, false)
    }
}

/// Whether `cards` are a natural: 21 in two cards.
fn is_natural(cards: &[u8]) -> bool {
    cards.len() == 2 && total(cards).0 == 21
}

/// What the hand is worth to a player who stuck on `player`, once the dealer has finished with
/// `dealer`.
fn outcome(player: &[u8], dealer: &[u8]) -> f64 {
    let (ours, theirs) = (total(player).0, total(dealer).0);
    if is_natural(player) {
        return if is_natural(dealer) { 0.0 } else { 1.0 };
    }
    if theirs > 21 || ours > theirs {
        1.0
    } else if ours < theirs {
        -1.0
    } else {
        0.0
    }
}

impl Environment for Blackjack {
    type State = Hand;
    type Action = Play;

    fn reset(&mut self) -> Hand {
        self.player = vec![self.card(), self.card()];
        self.dealer = vec![self.card(), self.card()];
        self.hand()
    }

    /// Hit or stick, or neither once bust.
    fn actions(&self, state: &Hand) -> Vec<Play> {
        if state.total > 21 {
            Vec::new()
        } else {
            vec![Play::Hit, Play::Stick]
        }
    }

    fn step(&mut self, action: &Play) -> Step<Hand> {
        let (reward, end) = match action {
            Play::Hit => {
                let card = self.card();
                self.player.push(card);
                if total(&self.player).0 > 21 {
                    (-1.0, Some(End::Terminated))
                } else {
                    (0.0, None)
                }
            }
            Play::Stick => {
                // A natural is settled on the cards dealt: the dealer takes no more.
                while !is_natural(&self.player) && total(&self.dealer).0 < 17 {
                    let card = self.card();
                    self.dealer.push(card);
                }
                (outcome(&self.player, &self.dealer), Some(End::Terminated))
            }
        };
        Step {
            state: self.hand(),
            reward,
            end,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ace_counts_eleven_unless_that_goes_over() {
        assert_eq!(total(&[1, 6]), (17, true));
        assert_eq!(total(&[1, 10]), (21, true));
        assert_eq!(total(&[1, 1]), (12, true));
        assert_eq!(total(&[1, 6, 10]), (17, false));
        assert_eq!(total(&[1, 1, 10]), (12, false));
        assert_eq!(total(&[10, 9]), (19, false));
        assert_eq!(total(&[10, 9, 5]), (24, false));
    }

    #[test]
    fn a_natural_is_twenty_one_in_two_cards() {
        assert!(is_natural(&[1, 10]));
        assert!(is_natural(&[10, 1]));
        assert!(!is_natural(&[10, 5, 6]));
        assert!(!is_natural(&[1, 9]));
    }

    #[test]
    fn the_higher_total_wins() {
        assert_eq!(outcome(&[10, 9], &[10, 8]), 1.0);
        assert_eq!(outcome(&[10, 7], &[10, 8]), -1.0);
        assert_eq!(outcome(&[10, 8], &[9, 9]), 0.0);
    }

    #[test]
    fn a_dealer_who_goes_over_loses() {
        assert_eq!(outcome(&[2, 2], &[10, 6, 10]), 1.0);
    }

    #[test]
    fn a_natural_beats_twenty_one_in_more_cards() {
        assert_eq!(outcome(&[1, 10], &[10, 5, 6]), 1.0);
        assert_eq!(outcome(&[1, 10], &[10, 1]), 0.0);
        // Only the player's natural counts for more: this is 21 against 21.
        assert_eq!(outcome(&[10, 5, 6], &[10, 1]), 0.0);
    }
}
