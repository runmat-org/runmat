//! Legacy generators selected by `rng(seed, 'v4' | 'v5uniform' | 'v5normal')`.
//!
//! - v4: the Park–Miller multiplicative congruential generator
//!   x(n) = 16807 x(n-1) mod (2^31 - 1); seed 0 selects 931316785, MATLAB 4's
//!   documented initial state.
//! - v5uniform: Marsaglia–Zaman subtract-with-borrow with lags 27 and 12 on
//!   53-bit fractions, combined by exclusive or with a 32-bit xorshift
//!   register that fills the low-order bits.
//! - v5normal: Marsaglia's SHR3 xorshift register summed with the CONG
//!   congruential generator 69069 x + 1234567.

use super::{expect_len, pair, push_pair, splitmix64};

const MCG_MODULUS: u64 = 2_147_483_647;
const MCG_MULTIPLIER: u64 = 16_807;
const MCG_V4_INITIAL: u32 = 931_316_785;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Mcg16807 {
    x: u32,
}

impl Mcg16807 {
    pub(super) fn seed(seed: u64) -> Self {
        let x = if seed == 0 {
            MCG_V4_INITIAL
        } else {
            match (seed % MCG_MODULUS) as u32 {
                0 => 1,
                x => x,
            }
        };
        Self { x }
    }

    fn step(&mut self) -> u32 {
        self.x = ((u64::from(self.x) * MCG_MULTIPLIER) % MCG_MODULUS) as u32;
        self.x
    }

    pub(super) fn next_f64(&mut self) -> f64 {
        f64::from(self.step()) / MCG_MODULUS as f64
    }

    pub(super) fn next_word(&mut self) -> u32 {
        self.step() << 1
    }

    pub(super) fn words(&self) -> Vec<u32> {
        vec![self.x]
    }

    pub(super) fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, 1, "v4")?;
        if words[0] == 0 || u64::from(words[0]) >= MCG_MODULUS {
            return Err("v4 State must be in [1, 2^31 - 2]".into());
        }
        Ok(Self { x: words[0] })
    }
}

const SWB_SLOTS: usize = 32;
const SWB_FRACTION: u64 = 1 << 53;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Swb2712 {
    /// 53-bit fractions; slot `index` holds x(n-32).
    x: [u64; SWB_SLOTS],
    index: usize,
    borrow: u64,
    shift: u32,
}

fn xorshift32(mut j: u32) -> u32 {
    j ^= j << 13;
    j ^= j >> 17;
    j ^ (j << 5)
}

impl Swb2712 {
    pub(super) fn seed(seed: u64) -> Self {
        let mut mix = seed;
        let x = std::array::from_fn(|_| splitmix64(&mut mix) >> 11);
        let shift = match seed as u32 {
            0 => 1 << 31,
            j => j,
        };
        Self {
            x,
            index: 0,
            borrow: 0,
            shift,
        }
    }

    fn step(&mut self) -> u64 {
        let lag27 = self.x[(self.index + 5) % SWB_SLOTS];
        let lag12 = self.x[(self.index + 20) % SWB_SLOTS];
        let (value, borrow) = match lag27.checked_sub(lag12 + self.borrow) {
            Some(value) => (value, 0),
            None => (lag27 + SWB_FRACTION - lag12 - self.borrow, 1),
        };
        self.x[self.index] = value;
        self.index = (self.index + 1) % SWB_SLOTS;
        self.borrow = borrow;
        self.shift = xorshift32(self.shift);
        value ^ u64::from(self.shift)
    }

    pub(super) fn next_f64(&mut self) -> f64 {
        ((self.step() >> 1) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
    }

    pub(super) fn next_word(&mut self) -> u32 {
        (self.step() >> 21) as u32
    }

    pub(super) fn words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(2 * SWB_SLOTS + 3);
        for &value in &self.x {
            push_pair(&mut out, value);
        }
        out.push(self.index as u32);
        out.push(self.borrow as u32);
        out.push(self.shift);
        out
    }

    pub(super) fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, 2 * SWB_SLOTS + 3, "v5uniform")?;
        let x: [u64; SWB_SLOTS] = std::array::from_fn(|i| pair(words, 2 * i));
        let index = words[2 * SWB_SLOTS] as usize;
        let borrow = u64::from(words[2 * SWB_SLOTS + 1]);
        let shift = words[2 * SWB_SLOTS + 2];
        if x.iter().any(|&v| v >= SWB_FRACTION) || index >= SWB_SLOTS || borrow > 1 || shift == 0 {
            return Err("v5uniform State has an out-of-range fraction, index, borrow or zero shift register".into());
        }
        Ok(Self {
            x,
            index,
            borrow,
            shift,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Shr3Cong {
    shr3: u32,
    cong: u32,
}

const SHR3_INITIAL: u32 = 123_456_789;
const CONG_INITIAL: u32 = 380_116_160;

impl Shr3Cong {
    pub(super) fn seed(seed: u64) -> Self {
        let shr3 = match SHR3_INITIAL ^ (seed as u32) {
            0 => SHR3_INITIAL,
            value => value,
        };
        Self {
            shr3,
            cong: CONG_INITIAL ^ ((seed >> 32) as u32),
        }
    }

    pub(super) fn next_u32(&mut self) -> u32 {
        let mut j = self.shr3;
        j ^= j << 17;
        j ^= j >> 13;
        j ^= j << 5;
        self.shr3 = j;
        self.cong = self.cong.wrapping_mul(69_069).wrapping_add(1_234_567);
        self.shr3.wrapping_add(self.cong)
    }

    pub(super) fn words(&self) -> Vec<u32> {
        vec![self.shr3, self.cong]
    }

    pub(super) fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, 2, "v5normal")?;
        if words[0] == 0 {
            return Err("v5normal State SHR3 word must be nonzero".into());
        }
        Ok(Self {
            shr3: words[0],
            cong: words[1],
        })
    }
}
