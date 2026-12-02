//! dSFMT-19937 (Saito and Matsumoto, double precision SIMD-oriented Fast
//! Mersenne Twister), parameters dSFMT2-19937:117-19:ffafffffffb3f-ffdfffc90fffd.
//! Seeding follows the reference `dsfmt_init_gen_rand`.

use super::expect_len;

const N: usize = 191;
const N64: usize = N * 2;
const POS1: usize = 117;
const SL1: u32 = 19;
const SR: u32 = 12;
const MSK1: u64 = 0x000f_faff_ffff_fb3f;
const MSK2: u64 = 0x000f_fdff_fc90_fffd;
const FIX1: u64 = 0x9001_4964_b32f_4329;
const FIX2: u64 = 0x3b8d_12ac_548a_7c7a;
const PCV1: u64 = 0x3d84_e1ac_0dc8_2880;
const PCV2: u64 = 0x0000_0000_0000_0001;
const LOW_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
const HIGH_CONST: u64 = 0x3FF0_0000_0000_0000;
const WORDS: usize = (N + 1) * 4 + 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Dsfmt {
    /// N 128-bit state words plus the `lung` word at index N.
    status: [[u64; 2]; N + 1],
    idx: usize,
}

impl Dsfmt {
    pub(super) fn seed(seed: u32) -> Self {
        let mut words = [0u32; (N + 1) * 4];
        words[0] = seed;
        for i in 1..words.len() {
            let prev = words[i - 1];
            words[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        let mut status = [[0u64; 2]; N + 1];
        for (i, slot) in status.iter_mut().enumerate() {
            for (half, value) in slot.iter_mut().enumerate() {
                let at = 4 * i + 2 * half;
                *value = u64::from(words[at]) | (u64::from(words[at + 1]) << 32);
            }
        }
        for slot in status.iter_mut().take(N) {
            for value in slot.iter_mut() {
                *value = (*value & LOW_MASK) | HIGH_CONST;
            }
        }
        let mut generator = Self { status, idx: N64 };
        generator.period_certification();
        generator
    }

    fn period_certification(&mut self) {
        let tmp0 = self.status[N][0] ^ FIX1;
        let tmp1 = self.status[N][1] ^ FIX2;
        let mut inner = (tmp0 & PCV1) ^ (tmp1 & PCV2);
        let mut shift = 32;
        while shift > 0 {
            inner ^= inner >> shift;
            shift >>= 1;
        }
        if inner & 1 == 0 {
            self.status[N][1] ^= 1;
        }
    }

    fn recursion(a: [u64; 2], b: [u64; 2], lung: &mut [u64; 2]) -> [u64; 2] {
        let [t0, t1] = a;
        let [l0, l1] = *lung;
        lung[0] = (t0 << SL1) ^ (l1 >> 32) ^ (l1 << 32) ^ b[0];
        lung[1] = (t1 << SL1) ^ (l0 >> 32) ^ (l0 << 32) ^ b[1];
        [
            (lung[0] >> SR) ^ (lung[0] & MSK1) ^ t0,
            (lung[1] >> SR) ^ (lung[1] & MSK2) ^ t1,
        ]
    }

    fn generate_all(&mut self) {
        let mut lung = self.status[N];
        for i in 0..N {
            let partner = if i < N - POS1 { i + POS1 } else { i + POS1 - N };
            self.status[i] = Self::recursion(self.status[i], self.status[partner], &mut lung);
        }
        self.status[N] = lung;
    }

    /// Bits of the next double in [1, 2), as `dsfmt_genrand_close1_open2`.
    pub(super) fn next_close_open_bits(&mut self) -> u64 {
        if self.idx >= N64 {
            self.generate_all();
            self.idx = 0;
        }
        let value = self.status[self.idx / 2][self.idx % 2];
        self.idx += 1;
        value
    }

    /// `dsfmt_genrand_open_open`: a double in (0, 1).
    pub(super) fn next_open_open(&mut self) -> f64 {
        f64::from_bits(self.next_close_open_bits() | 1) - 1.0
    }

    pub(super) fn words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(WORDS);
        for slot in &self.status {
            for &value in slot {
                out.push(value as u32);
                out.push((value >> 32) as u32);
            }
        }
        out.push(self.idx as u32);
        out
    }

    pub(super) fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, WORDS, "simdTwister")?;
        let idx = words[WORDS - 1] as usize;
        if idx > N64 {
            return Err(format!("simdTwister State index must be at most {N64}"));
        }
        let mut status = [[0u64; 2]; N + 1];
        for (i, slot) in status.iter_mut().enumerate() {
            for (half, value) in slot.iter_mut().enumerate() {
                let at = 4 * i + 2 * half;
                *value = u64::from(words[at]) | (u64::from(words[at + 1]) << 32);
            }
        }
        if status[..N]
            .iter()
            .flatten()
            .any(|value| value & !LOW_MASK != HIGH_CONST)
        {
            return Err("simdTwister State words must encode doubles in [1, 2)".into());
        }
        Ok(Self { status, idx })
    }
}
