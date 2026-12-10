/// Random numbers that are the same for the same seed on every machine: `SplitMix64`. Not for
/// secrets.
#[derive(Debug, Clone)]
pub(crate) struct Random {
    state: u64,
}

impl Random {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// 32 random bits: the top half of the next `SplitMix64` output.
    fn bits(&mut self) -> u32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut bits = self.state;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        bits ^= bits >> 31;
        (bits >> 32) as u32
    }

    /// From 0 up to, but not including, 1.
    pub(crate) fn unit(&mut self) -> f64 {
        f64::from(self.bits()) / 4_294_967_296.0
    }

    /// A whole number below `n`, each about as likely as the others. `n` is above 0 and far
    /// below 2^32: it counts actions, or the steps Dyna-Q remembers.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        let scaled = (u64::from(self.bits()) * n as u64) >> 32;
        usize::try_from(scaled).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_seed_gives_the_same_numbers() {
        let (mut a, mut b) = (Random::new(7), Random::new(7));
        assert!((0..100).all(|_| a.bits() == b.bits()));
    }

    #[test]
    fn numbers_stay_in_range_and_reach_every_value() {
        let mut random = Random::new(0);
        let mut seen = [false; 5];
        for _ in 0..1_000 {
            let unit = random.unit();
            assert!((0.0..1.0).contains(&unit));
            seen[random.below(5)] = true;
        }
        assert_eq!(seen, [true; 5]);
    }
}
