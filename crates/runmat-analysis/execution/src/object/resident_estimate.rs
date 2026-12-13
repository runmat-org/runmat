//! Typed resident-byte estimate of a chunked input payload, profiled once per exact content.
//!
//! Every phase that plans or admits work re-derives the resource facts of its inputs, and each
//! derivation profiles every input payload to estimate its decoded size. Publishing a
//! nonlinear study re-plans the same block, state and source payloads many times, so the
//! profile scans of identical bytes dominate planning.
//!
//! The estimate is a pure function of the chunk bytes. This memo keys it by SHA-256 over each
//! chunk's length and bytes, as read now. Hashing costs a fraction of a profile scan, and a key
//! never trusts a descriptor or manifest digest, so changed bytes always profile afresh. The
//! memo holds at most `CAPACITY` entries for the process and starts over when full.
use runmat_canonical_codec::{CanonicalCodecControl, CanonicalCodecError};
use runmat_execution::{Digest, DigestStream};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const CAPACITY: usize = 4096;

fn memo() -> &'static Mutex<HashMap<Digest, u64>> {
    static MEMO: OnceLock<Mutex<HashMap<Digest, u64>>> = OnceLock::new();
    MEMO.get_or_init(Default::default)
}

/// The estimate for these exact chunks, profiled only on the first request for their content.
pub(super) fn estimate<'a>(
    chunks: &[&'a [u8]],
    control: &dyn CanonicalCodecControl,
) -> Result<u64, CanonicalCodecError> {
    let mut key = DigestStream::new();
    key.update(b"runmat-typed-resident-estimate/v1\0");
    for chunk in chunks {
        key.update(&(chunk.len() as u64).to_le_bytes());
        key.update(chunk);
    }
    let key = key.finish();
    if let Some(estimate) = memo().lock().ok().and_then(|held| held.get(&key).copied()) {
        return Ok(estimate);
    }
    count_profile();
    let estimate = runmat_canonical_codec::canonical_chunked_payload_typed_resident_bytes_estimate(
        chunks.iter().copied(),
        control,
    )?;
    if let Ok(mut held) = memo().lock() {
        if held.len() >= CAPACITY {
            held.clear();
        }
        held.insert(key, estimate);
    }
    Ok(estimate)
}

#[cfg(test)]
thread_local! {
    static PROFILES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn count_profile() {
    #[cfg(test)]
    PROFILES.with(|count| count.set(count.get() + 1));
}

/// Profile scans run by this thread so far (tests only).
#[cfg(test)]
pub(crate) fn profiles() -> u64 {
    PROFILES.with(std::cell::Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Never;
    impl CanonicalCodecControl for Never {
        fn is_cancelled(&self) -> bool {
            false
        }
    }

    #[test]
    fn identical_chunks_profile_once_and_changed_bytes_profile_afresh() {
        let limits = runmat_canonical_codec::CanonicalLimits::content_bounded(1 << 20, 65_536, 64);
        let values: Vec<f64> = (0..512).map(|i| i as f64 * 0.25 + 7.0e-3).collect();
        let bytes = runmat_canonical_codec::encode_contract(
            b"runmat-resident-estimate-test/v1\0",
            "resident-estimate-test",
            &values,
            limits,
        )
        .unwrap();
        // Inputs carry the whole contract encoding, prefix included, split into chunks.
        let payload = bytes.as_slice();
        let (a, b) = payload.split_at(payload.len() / 2);
        let direct =
            runmat_canonical_codec::canonical_chunked_payload_typed_resident_bytes_estimate(
                [a, b],
                &Never,
            )
            .unwrap();
        let control = Never;
        let before = profiles();
        for _ in 0..32 {
            assert_eq!(estimate(&[a, b], &control).unwrap(), direct);
        }
        assert_eq!(profiles(), before + 1);
        // Separately held copies of the same bytes reuse the estimate.
        let (a2, b2) = (a.to_vec(), b.to_vec());
        assert_eq!(estimate(&[&a2, &b2], &control).unwrap(), direct);
        assert_eq!(profiles(), before + 1);
        // Other chunk boundaries are another key, and changed bytes are profiled afresh.
        let mut changed = payload.to_vec();
        let last = changed.len() - 1;
        changed[last] ^= 1;
        let _ = estimate(&[&changed], &control);
        assert_eq!(profiles(), before + 2);
        let _ = estimate(&[payload], &control);
        assert_eq!(profiles(), before + 3);
    }
}
