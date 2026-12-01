//! Counter-based generators from Salmon, Moraes, Dror and Shaw, "Parallel
//! random numbers: as easy as 1, 2, 3" (SC11): Philox4x32-10 and
//! Threefry4x64-20. The seed is the key and the counter starts at zero.

use super::{expect_len, pair, push_pair};

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

pub(super) fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for round in 0..10 {
        if round != 0 {
            key[0] = key[0].wrapping_add(PHILOX_W0);
            key[1] = key[1].wrapping_add(PHILOX_W1);
        }
        let p0 = u64::from(PHILOX_M0) * u64::from(ctr[0]);
        let p1 = u64::from(PHILOX_M1) * u64::from(ctr[2]);
        ctr = [
            (p1 >> 32) as u32 ^ ctr[1] ^ key[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ ctr[3] ^ key[1],
            p0 as u32,
        ];
    }
    ctr
}

const THREEFRY_PARITY: u64 = 0x1BD1_1BDA_A9FC_1A22;
const THREEFRY_ROTATIONS: [[u32; 2]; 8] = [
    [14, 16],
    [52, 57],
    [23, 40],
    [5, 37],
    [25, 33],
    [46, 12],
    [58, 22],
    [32, 32],
];

pub(super) fn threefry4x64_20(ctr: [u64; 4], key: [u64; 4]) -> [u64; 4] {
    let ks = [
        key[0],
        key[1],
        key[2],
        key[3],
        THREEFRY_PARITY ^ key[0] ^ key[1] ^ key[2] ^ key[3],
    ];
    let mut x: [u64; 4] = std::array::from_fn(|i| ctr[i].wrapping_add(ks[i]));
    for round in 0..20 {
        let [a, b] = THREEFRY_ROTATIONS[round % 8];
        if round % 2 == 0 {
            x[0] = x[0].wrapping_add(x[1]);
            x[1] = x[1].rotate_left(a) ^ x[0];
            x[2] = x[2].wrapping_add(x[3]);
            x[3] = x[3].rotate_left(b) ^ x[2];
        } else {
            x[0] = x[0].wrapping_add(x[3]);
            x[3] = x[3].rotate_left(a) ^ x[0];
            x[2] = x[2].wrapping_add(x[1]);
            x[1] = x[1].rotate_left(b) ^ x[2];
        }
        if round % 4 == 3 {
            let s = round / 4 + 1;
            for (i, word) in x.iter_mut().enumerate() {
                *word = word.wrapping_add(ks[(s + i) % 5]);
            }
            x[3] = x[3].wrapping_add(s as u64);
        }
    }
    x
}

fn add_u128_to_u32x4(ctr: &mut [u32; 4], amount: u128) {
    let value = ctr
        .iter()
        .enumerate()
        .fold(0u128, |acc, (i, &w)| acc | (u128::from(w) << (32 * i)))
        .wrapping_add(amount);
    *ctr = std::array::from_fn(|i| (value >> (32 * i)) as u32);
}

/// Philox4x32-10; the counter's four words run low to high.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Philox {
    key: [u32; 2],
    ctr: [u32; 4],
    pos: usize,
    block: [u32; 4],
}

impl Philox {
    pub(super) fn seed(seed: u64) -> Self {
        Self::at([seed as u32, (seed >> 32) as u32], [0; 4], 0)
    }

    fn at(key: [u32; 2], ctr: [u32; 4], pos: usize) -> Self {
        Self {
            key,
            ctr,
            pos,
            block: philox4x32_10(ctr, key),
        }
    }

    pub(super) fn next_u32(&mut self) -> u32 {
        let word = self.block[self.pos];
        self.pos += 1;
        if self.pos == 4 {
            add_u128_to_u32x4(&mut self.ctr, 1);
            *self = Self::at(self.key, self.ctr, 0);
        }
        word
    }

    pub(super) fn skip_words(&mut self, words: u64) {
        let total = self.pos as u128 + u128::from(words);
        add_u128_to_u32x4(&mut self.ctr, total / 4);
        *self = Self::at(self.key, self.ctr, (total % 4) as usize);
    }

    pub(super) fn words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(7);
        out.extend_from_slice(&self.key);
        out.extend_from_slice(&self.ctr);
        out.push(self.pos as u32);
        out
    }

    pub(super) fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, 7, "philox")?;
        if words[6] >= 4 {
            return Err("philox State position must be below 4".into());
        }
        Ok(Self::at(
            [words[0], words[1]],
            [words[2], words[3], words[4], words[5]],
            words[6] as usize,
        ))
    }
}

/// Threefry4x64-20 with key [seed, 0, 0, 0]; the counter's four words run
/// low to high.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Threefry {
    key: [u64; 4],
    ctr: [u64; 4],
    pos: usize,
    block: [u64; 4],
}

impl Threefry {
    pub(super) fn seed(seed: u64) -> Self {
        Self::at([seed, 0, 0, 0], [0; 4], 0)
    }

    fn at(key: [u64; 4], ctr: [u64; 4], pos: usize) -> Self {
        Self {
            key,
            ctr,
            pos,
            block: threefry4x64_20(ctr, key),
        }
    }

    fn add(&mut self, amount: u128) {
        let mut carry = amount;
        for word in self.ctr.iter_mut() {
            let sum = u128::from(*word) + (carry & u128::from(u64::MAX));
            *word = sum as u64;
            carry = (carry >> 64) + (sum >> 64);
        }
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        let word = self.block[self.pos];
        self.pos += 1;
        if self.pos == 4 {
            self.add(1);
            *self = Self::at(self.key, self.ctr, 0);
        }
        word
    }

    pub(super) fn skip_words(&mut self, words: u64) {
        let total = self.pos as u128 + u128::from(words);
        self.add(total / 4);
        *self = Self::at(self.key, self.ctr, (total % 4) as usize);
    }

    pub(super) fn words(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(17);
        for &word in self.key.iter().chain(self.ctr.iter()) {
            push_pair(&mut out, word);
        }
        out.push(self.pos as u32);
        out
    }

    pub(super) fn from_words(words: &[u32]) -> Result<Self, String> {
        expect_len(words, 17, "threefry")?;
        if words[16] >= 4 {
            return Err("threefry State position must be below 4".into());
        }
        Ok(Self::at(
            std::array::from_fn(|i| pair(words, 2 * i)),
            std::array::from_fn(|i| pair(words, 8 + 2 * i)),
            words[16] as usize,
        ))
    }
}
