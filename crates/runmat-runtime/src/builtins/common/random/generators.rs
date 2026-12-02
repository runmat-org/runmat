//! The non-twister generators `rng` selects: simdTwister (dSFMT-19937),
//! combRecursive (MRG32k3a), multFibonacci (MLFG 6331_64), philox
//! (Philox4x32-10), threefry (Threefry4x64-20) and the legacy v4
//! (multiplicative congruential 16807), v5uniform (subtract-with-borrow
//! 27/12 with a shift register) and v5normal (SHR3 plus CONG) forms.
//!
//! Each recurrence is an independent Rust implementation of its published
//! algorithm and is checked against the published reference outputs in the
//! tests: dSFMT's `dSFMT.19937.out.txt`, L'Ecuyer's MRG32k3a reference
//! sequence and the Random123 known-answer vectors. The mapping from an `rng`
//! seed to the generator state and from words to doubles is RunMat's and is
//! documented on the rng reference page.

mod counter;
mod dsfmt;
mod legacy;

use counter::{Philox, Threefry};
use dsfmt::Dsfmt;
use legacy::{Mcg16807, Shr3Cong, Swb2712};

/// Normal transform each generator uses for `randn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NormalTransform {
    Ziggurat,
    Inversion,
    Polar,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Engine {
    SimdTwister(Box<Dsfmt>),
    CombRecursive(Mrg32k3a),
    MultFibonacci(Box<Mlfg>),
    Philox(Philox),
    Threefry(Threefry),
    V4(Mcg16807),
    V5Uniform(Box<Swb2712>),
    V5Normal(Shr3Cong),
}

/// Generators other than twister, in the order the rng page lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum EngineKind {
    SimdTwister,
    CombRecursive,
    MultFibonacci,
    Philox,
    Threefry,
    V4,
    V5Uniform,
    V5Normal,
}

impl EngineKind {
    pub(crate) const ALL: [EngineKind; 8] = [
        EngineKind::SimdTwister,
        EngineKind::CombRecursive,
        EngineKind::MultFibonacci,
        EngineKind::Philox,
        EngineKind::Threefry,
        EngineKind::V4,
        EngineKind::V5Uniform,
        EngineKind::V5Normal,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            EngineKind::SimdTwister => "simdTwister",
            EngineKind::CombRecursive => "combRecursive",
            EngineKind::MultFibonacci => "multFibonacci",
            EngineKind::Philox => "philox",
            EngineKind::Threefry => "threefry",
            EngineKind::V4 => "v4",
            EngineKind::V5Uniform => "v5uniform",
            EngineKind::V5Normal => "v5normal",
        }
    }

    /// Generator names are matched case-insensitively, like rng's keywords.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.as_str().eq_ignore_ascii_case(name))
    }

    pub(crate) fn normal_transform(self) -> NormalTransform {
        match self {
            EngineKind::CombRecursive | EngineKind::Philox | EngineKind::Threefry => {
                NormalTransform::Inversion
            }
            EngineKind::V4 => NormalTransform::Polar,
            EngineKind::SimdTwister
            | EngineKind::MultFibonacci
            | EngineKind::V5Uniform
            | EngineKind::V5Normal => NormalTransform::Ziggurat,
        }
    }
}

/// A double in (0, 1) from the top 52 bits of a word; never 0 or 1.
fn open_unit_from_u64(word: u64) -> f64 {
    ((word >> 12) as f64 + 0.5) * (1.0 / 4_503_599_627_370_496.0)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl Engine {
    pub(crate) fn seeded(kind: EngineKind, seed: u64) -> Self {
        match kind {
            EngineKind::SimdTwister => Engine::SimdTwister(Box::new(Dsfmt::seed(seed as u32))),
            EngineKind::CombRecursive => Engine::CombRecursive(Mrg32k3a::seed(seed)),
            EngineKind::MultFibonacci => Engine::MultFibonacci(Box::new(Mlfg::seed(seed))),
            EngineKind::Philox => Engine::Philox(Philox::seed(seed)),
            EngineKind::Threefry => Engine::Threefry(Threefry::seed(seed)),
            EngineKind::V4 => Engine::V4(Mcg16807::seed(seed)),
            EngineKind::V5Uniform => Engine::V5Uniform(Box::new(Swb2712::seed(seed))),
            EngineKind::V5Normal => Engine::V5Normal(Shr3Cong::seed(seed)),
        }
    }

    pub(crate) fn kind(&self) -> EngineKind {
        match self {
            Engine::SimdTwister(_) => EngineKind::SimdTwister,
            Engine::CombRecursive(_) => EngineKind::CombRecursive,
            Engine::MultFibonacci(_) => EngineKind::MultFibonacci,
            Engine::Philox(_) => EngineKind::Philox,
            Engine::Threefry(_) => EngineKind::Threefry,
            Engine::V4(_) => EngineKind::V4,
            Engine::V5Uniform(_) => EngineKind::V5Uniform,
            Engine::V5Normal(_) => EngineKind::V5Normal,
        }
    }

    /// One uniform double in (0, 1).
    pub(crate) fn next_f64(&mut self) -> f64 {
        match self {
            Engine::SimdTwister(g) => g.next_open_open(),
            Engine::CombRecursive(g) => g.next_f64(),
            Engine::MultFibonacci(g) => open_unit_from_u64(g.next_u64()),
            Engine::Philox(g) => {
                let high = u64::from(g.next_u32());
                open_unit_from_u64((high << 32) | u64::from(g.next_u32()))
            }
            Engine::Threefry(g) => open_unit_from_u64(g.next_u64()),
            Engine::V4(g) => g.next_f64(),
            Engine::V5Uniform(g) => g.next_f64(),
            Engine::V5Normal(g) => (f64::from(g.next_u32()) + 0.5) * (1.0 / 4_294_967_296.0),
        }
    }

    /// One 32-bit word, for the Ziggurat transform and integer draws.
    pub(crate) fn next_u32(&mut self) -> u32 {
        match self {
            Engine::SimdTwister(g) => (g.next_close_open_bits() >> 20) as u32,
            Engine::CombRecursive(g) => g.next_word(),
            Engine::MultFibonacci(g) => (g.next_u64() >> 32) as u32,
            Engine::Philox(g) => g.next_u32(),
            Engine::Threefry(g) => (g.next_u64() >> 32) as u32,
            Engine::V4(g) => g.next_word(),
            Engine::V5Uniform(g) => g.next_word(),
            Engine::V5Normal(g) => g.next_u32(),
        }
    }

    /// Advance past `count` uniform draws, exactly as `count` calls to
    /// `next_f64` would.
    pub(crate) fn advance_uniforms(&mut self, count: u64) {
        match self {
            Engine::Philox(g) => g.skip_words(count.saturating_mul(2)),
            Engine::Threefry(g) => g.skip_words(count),
            _ => {
                for _ in 0..count {
                    self.next_f64();
                }
            }
        }
    }

    /// State words for the `State` field of `rng`'s structure.
    pub(crate) fn words(&self) -> Vec<u32> {
        match self {
            Engine::SimdTwister(g) => g.words(),
            Engine::CombRecursive(g) => g.words(),
            Engine::MultFibonacci(g) => g.words(),
            Engine::Philox(g) => g.words(),
            Engine::Threefry(g) => g.words(),
            Engine::V4(g) => g.words(),
            Engine::V5Uniform(g) => g.words(),
            Engine::V5Normal(g) => g.words(),
        }
    }

    pub(crate) fn from_words(kind: EngineKind, words: &[u32]) -> Result<Self, String> {
        Ok(match kind {
            EngineKind::SimdTwister => Engine::SimdTwister(Box::new(Dsfmt::from_words(words)?)),
            EngineKind::CombRecursive => Engine::CombRecursive(Mrg32k3a::from_words(words)?),
            EngineKind::MultFibonacci => Engine::MultFibonacci(Box::new(Mlfg::from_words(words)?)),
            EngineKind::Philox => Engine::Philox(Philox::from_words(words)?),
            EngineKind::Threefry => Engine::Threefry(Threefry::from_words(words)?),
            EngineKind::V4 => Engine::V4(Mcg16807::from_words(words)?),
            EngineKind::V5Uniform => Engine::V5Uniform(Box::new(Swb2712::from_words(words)?)),
            EngineKind::V5Normal => Engine::V5Normal(Shr3Cong::from_words(words)?),
        })
    }
}

fn expect_len(words: &[u32], len: usize, name: &str) -> Result<(), String> {
    if words.len() == len {
        Ok(())
    } else {
        Err(format!(
            "{name} State must be a {len}-by-1 uint32 array, got {} words",
            words.len()
        ))
    }
}

fn pair(words: &[u32], at: usize) -> u64 {
    u64::from(words[at]) | (u64::from(words[at + 1]) << 32)
}

fn push_pair(out: &mut Vec<u32>, value: u64) {
    out.push(value as u32);
    out.push((value >> 32) as u32);
}

/// L'Ecuyer's MRG32k3a combined multiple recursive generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Mrg32k3a {
    s: [u64; 6],
}

const MRG_M1: u64 = 4_294_967_087;
const MRG_M2: u64 = 4_294_944_443;
const MRG_NORM: f64 = 2.328_306_549_295_728e-10;

impl Mrg32k3a {
    /// Seed 0 selects L'Ecuyer's reference seed (all components 12345).
    fn seed(seed: u64) -> Self {
        let first = (12_345 + seed % (MRG_M1 - 12_345)) % MRG_M1;
        let second = (12_345 + seed % (MRG_M2 - 12_345)) % MRG_M2;
        Self {
            s: [first, first, first, second, second, second],
        }
    }

    fn step(&mut self) -> (u64, u64) {
        let s = &mut self.s;
        let p1 = ((1_403_580 * s[1]) as i128 - (810_728 * s[0]) as i128).rem_euclid(MRG_M1 as i128)
            as u64;
        s[0] = s[1];
        s[1] = s[2];
        s[2] = p1;
        let p2 = ((527_612 * s[5]) as i128 - (1_370_589 * s[3]) as i128).rem_euclid(MRG_M2 as i128)
            as u64;
        s[3] = s[4];
        s[4] = s[5];
        s[5] = p2;
        (p1, p2)
    }

    fn next_f64(&mut self) -> f64 {
        let (p1, p2) = self.step();
        if p1 > p2 {
            (p1 - p2) as f64 * MRG_NORM
        } else {
            (p1 + MRG_M1 - p2) as f64 * MRG_NORM
        }
    }

    fn next_word(&mut self) -> u32 {
        let (p1, p2) = self.step();
        (if p1 > p2 { p1 - p2 } else { p1 + MRG_M1 - p2 }) as u32
    }

    fn words(&self) -> Vec<u32> {
        self.s.iter().map(|&v| v as u32).collect()
    }

    fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, 6, "combRecursive")?;
        let s: [u64; 6] = std::array::from_fn(|i| u64::from(words[i]));
        let valid_first = s[..3].iter().all(|&v| v < MRG_M1) && s[..3].iter().any(|&v| v != 0);
        let valid_second = s[3..].iter().all(|&v| v < MRG_M2) && s[3..].iter().any(|&v| v != 0);
        if !(valid_first && valid_second) {
            return Err(
                "combRecursive State components must be below their moduli and not all zero".into(),
            );
        }
        Ok(Self { s })
    }
}

/// Multiplicative lagged Fibonacci generator, lags 63 and 31, modulo 2^64:
/// x(n) = x(n-63) * x(n-31). Every lag word is odd.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Mlfg {
    lags: [u64; 63],
    index: usize,
}

impl Mlfg {
    fn seed(seed: u64) -> Self {
        let mut mix = seed;
        let lags = std::array::from_fn(|_| splitmix64(&mut mix) | 1);
        Self { lags, index: 0 }
    }

    fn next_u64(&mut self) -> u64 {
        // lags[index] holds x(n-63); x(n-31) is 32 slots later in the ring.
        let short = self.lags[(self.index + 32) % 63];
        let value = self.lags[self.index].wrapping_mul(short);
        self.lags[self.index] = value;
        self.index = (self.index + 1) % 63;
        value
    }

    fn words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(127);
        for &lag in &self.lags {
            push_pair(&mut out, lag);
        }
        out.push(self.index as u32);
        out
    }

    fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, 127, "multFibonacci")?;
        let lags: [u64; 63] = std::array::from_fn(|i| pair(words, 2 * i));
        let index = words[126] as usize;
        if index >= 63 || lags.iter().any(|lag| lag & 1 == 0) {
            return Err("multFibonacci State needs 63 odd lag words and an index below 63".into());
        }
        Ok(Self { lags, index })
    }
}

#[cfg(test)]
#[path = "generators/tests.rs"]
mod tests;
