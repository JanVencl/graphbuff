//! A seeded pseudo-random number generator: SplitMix64.
//!
//! * The numbers depend on the seed alone: no OS entropy, no dependencies, the same on
//!   every target.
//! * The sequence is fixed: HNSW graphs and PLAID centroids are built from it.

/// SplitMix64 (Steele, Lea and Flood, 2014), as in Vigna's reference `splitmix64.c`: each
/// number adds a fixed odd constant to the state and returns the state mixed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator whose state is `seed`.
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64 { state: seed }
    }

    /// The state. `SplitMix64::new(state)` goes on with the same numbers.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// The next number.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// The next number modulo `n`: in `0..n`, slightly biased unless `n` is a power of two.
    /// Panics if `n` is 0.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Stream `key` of this generator: a generator seeded with the number this one would
    /// give after `key` others, worked out without stepping. This one does not move.
    pub fn stream(&self, key: u64) -> SplitMix64 {
        let mut at = SplitMix64::new(self.state.wrapping_add(key.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        SplitMix64::new(at.next_u64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first five numbers from `seed`, and the state after them.
    fn first(seed: u64) -> (Vec<u64>, u64) {
        let mut r = SplitMix64::new(seed);
        let numbers = (0..5).map(|_| r.next_u64()).collect();
        (numbers, r.state())
    }

    #[test]
    fn the_reference_sequence() {
        // What the reference `splitmix64.c` gives from these states.
        let zero = vec![
            0xE220_A839_7B1D_CDAF,
            0x6E78_9E6A_A1B9_65F4,
            0x06C4_5D18_8009_454F,
            0xF88B_B8A8_724C_81EC,
            0x1B39_896A_51A8_749B,
        ];
        assert_eq!(first(0), (zero, 0x1715_609F_7C74_6C69));
        let other = vec![
            0x599E_D017_FB08_FC85,
            0x2C73_F084_5854_0FA5,
            0x883E_BCE5_A3F2_7C77,
            0x3FBE_F740_E917_7B3F,
            0xE3B8_3467_08CB_5ECD,
        ];
        assert_eq!(first(1_234_567), (other, 0x1715_609F_7C87_42F0));
    }

    #[test]
    fn the_state_goes_on_with_the_same_numbers() {
        let mut a = SplitMix64::new(42);
        a.next_u64();
        let mut b = SplitMix64::new(a.state());
        assert_eq!(a, b);
        assert!((0..100).all(|_| a.next_u64() == b.next_u64()));
    }

    #[test]
    fn a_stream_is_seeded_with_a_later_number() {
        let parent = SplitMix64::new(99);
        let mut walk = parent.clone();
        for key in 0..5 {
            let n = walk.next_u64();
            assert_eq!(parent.stream(key), SplitMix64::new(n));
        }
        assert_eq!(parent, SplitMix64::new(99));
        assert_ne!(parent.stream(1).stream(2), parent.stream(2).stream(1));
    }

    #[test]
    fn below_is_the_remainder() {
        let (mut a, mut b) = (SplitMix64::new(7), SplitMix64::new(7));
        for n in [1, 2, 3, 10, 1000, usize::MAX] {
            let x = a.below(n);
            assert!(x < n);
            assert_eq!(x as u64, b.next_u64() % n as u64);
        }
    }
}
