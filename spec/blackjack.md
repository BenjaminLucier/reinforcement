---
code: [src/environments/blackjack.rs]
tests: [tests/blackjack.rs]
---
# Blackjack

One hand of blackjack against a dealer. From Sutton and Barto, Example 5.1.

## How it works
The player and the dealer are each dealt two cards, and one of the dealer's shows. The state is
the player's total, the dealer's showing card, and whether the player holds an ace counted as 11.
The player hits, taking a card, or sticks. After a stick the dealer takes cards, and the totals
are compared.

## Rules
- Cards come from a deck that never runs out: an ace, 2 to 9, and four kinds that count 10, each
  of the thirteen as likely as the others.
- An ace counts 11 unless that takes the total over 21, and then 1. An ace counted 11 is usable.
- The dealer's card is given as 1 for an ace and 10 for a ten or a face card.
- Hitting takes one card. Going over 21 loses: -1, and the episode terminates.
- Sticking terminates the episode. The dealer takes cards until their total is 17 or more,
  counting an ace as 11 where they can.
- A dealer who goes over 21 loses. Otherwise the higher total wins: 1 for a win, -1 for a loss,
  0 for a draw.
- A natural, 21 in the first two cards, wins against anything but the dealer's natural, which
  draws. The dealer takes no more cards against a natural.
- A dealer's natural against 21 in more than two cards is a draw: only the player's natural
  counts for more.
- Both plays are listed in every hand, and none once bust.
- The seed is 0 unless told otherwise. The same seed deals the same cards for the same plays.

## Not obvious
The player is not made to hit below 12, as the book's player is. Hitting there can't go bust, so
it is always right, and a learner finds that out. That gives 280 states to the book's 200.

The state after a stick is the hand as it was. The dealer's play shows only in the reward.

Sticking only on 20 or 21, the policy the book evaluates, loses about 0.35 a hand. The best fixed
total to stick on is 15 or 16, at about -0.07. `Sarsa` and `QLearning` with a learning rate by
visits and 300,000 hands learn play worth about -0.045, close to the best there is for these
rules.
`MonteCarlo`, the book's own method for it, learns play worth about -0.051 from as many hands.

A learning rate by visits suits it because the cards don't change: each value becomes the average
of how such hands turned out.
