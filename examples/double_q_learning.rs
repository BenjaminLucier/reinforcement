//! Double Q-learning against the maximization bias, in Sutton and Barto's Example 6.7.
//! Run with `cargo run --example double_q_learning`.

use reinforcement::{DoubleQLearning, End, Environment, Learn, QLearning, Step};

// ANCHOR: environment
/// From A, right ends the episode with nothing, and left leads to B with nothing. From B, each
/// of 10 actions ends it with a reward drawn from a normal distribution with a mean of -0.1, so
/// left is worth -0.1 and right 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Place {
    A,
    B,
    Out,
}

struct Bias {
    place: Place,
    noise: Noise,
    /// For each episode, whether the first move went left.
    went_left: Vec<bool>,
}

impl Environment for Bias {
    type State = Place;
    type Action = usize;

    fn reset(&mut self) -> Place {
        self.place = Place::A;
        self.place
    }

    fn actions(&self, place: &Place) -> Vec<usize> {
        match place {
            Place::A => vec![0, 1], // left, right
            Place::B => (0..10).collect(),
            Place::Out => Vec::new(),
        }
    }

    fn step(&mut self, action: &usize) -> Step<Place> {
        let (place, reward) = match (self.place, action) {
            (Place::A, 0) => (Place::B, 0.0),
            (Place::A, _) => (Place::Out, 0.0),
            _ => (Place::Out, -0.1 + self.noise.normal()),
        };
        if self.place == Place::A {
            self.went_left.push(place == Place::B);
        }
        self.place = place;
        let end = (place == Place::Out).then_some(End::Terminated);
        Step {
            state: place,
            reward,
            end,
        }
    }
}
// ANCHOR_END: environment

fn main() -> reinforcement::Result<()> {
    // ANCHOR: compare
    // How often each goes left from A in episodes 10 to 49, over 300 runs of 50 episodes.
    let share_left = |double: bool| -> reinforcement::Result<f64> {
        let (mut left, mut counted) = (0, 0);
        for run in 0..300 {
            let mut bias = Bias {
                place: Place::A,
                noise: Noise(run),
                went_left: Vec::new(),
            };
            if double {
                DoubleQLearning::new()
                    .with_episodes(50)
                    .with_seed(run)
                    .learn(&mut bias)?;
            } else {
                QLearning::new()
                    .with_episodes(50)
                    .with_seed(run)
                    .learn(&mut bias)?;
            }
            left += bias.went_left[10..]
                .iter()
                .map(|&went| u32::from(went))
                .sum::<u32>();
            counted += 40;
        }
        Ok(f64::from(left) / f64::from(counted))
    };
    let (q_learning, double) = (share_left(false)?, share_left(true)?);
    println!("left from A: Q-learning {q_learning:.2}, double Q-learning {double:.2}");
    // ANCHOR_END: compare
    // Q-learning goes left, the worse way, about 9 times in 10. Double Q-learning about 2 in 10,
    // near the 5% that epsilon's random moves alone would give.
    assert!(q_learning > 0.85);
    assert!(double < 0.25);
    Ok(())
}

/// Random numbers for the rewards at B: `SplitMix64`, seeded per run.
struct Noise(u64);

impl Noise {
    /// From 0 up to 1.
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        f64::from(u32::try_from(z >> 32).unwrap_or(0)) / 4_294_967_296.0
    }

    /// Roughly from the standard normal: twelve uniform numbers added up, less 6.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }
}
