//! Canonical serialization profile of an immutable contract, derived once per value.
//!
//! A coordinator re-admits its retained memory before and after every phase it runs or
//! replays. When it holds a large immutable contract (a nonlinear block with its accepted
//! point history, for example), profiling that contract on every admission costs a full
//! traversal each time. The owner keeps a `ProfileMemo` beside the content instead:
//!
//! - The owner gives no `&mut` access to the content, so the held profile always describes
//!   the content beside it.
//! - The profile is stored with the limits it was derived under. A request under other limits
//!   derives again and keeps the first stored entry.
//! - A decoded value starts with an empty memo. Cloning copies the memo with the content.
//!   Equality, encoding and decoding ignore it.
use runmat_canonical_codec::{CanonicalCodecError, CanonicalLimits, SerializedCanonicalProfile};
use std::sync::OnceLock;

#[derive(Default)]
pub struct ProfileMemo(OnceLock<(CanonicalLimits, SerializedCanonicalProfile)>);

impl ProfileMemo {
    /// The profile held for `limits`, or `derive()` stored for later calls.
    pub fn get_or_derive(
        &self,
        limits: CanonicalLimits,
        derive: impl FnOnce() -> Result<SerializedCanonicalProfile, CanonicalCodecError>,
    ) -> Result<SerializedCanonicalProfile, CanonicalCodecError> {
        if let Some((held_limits, profile)) = self.0.get() {
            if *held_limits == limits {
                return Ok(*profile);
            }
        }
        count_derivation();
        let profile = derive()?;
        let _ = self.0.set((limits, profile));
        Ok(profile)
    }
}

impl Clone for ProfileMemo {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl PartialEq for ProfileMemo {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for ProfileMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ProfileMemo")
    }
}

#[cfg(test)]
thread_local! {
    static DERIVATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Records one memoized profile derivation on this thread (tests only).
pub fn count_derivation() {
    #[cfg(test)]
    DERIVATIONS.with(|count| count.set(count.get() + 1));
}

/// Memoized profile derivations on this thread so far (tests only).
#[cfg(test)]
pub fn derivations() -> u64 {
    DERIVATIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_once_per_limits_and_keeps_the_first_profile() {
        let limits = CanonicalLimits::content_bounded(1 << 20, 65_536, 64);
        let other = CanonicalLimits::content_bounded(1 << 21, 65_536, 64);
        let profile =
            runmat_canonical_codec::profile_serialized(&[1.0_f64; 8], limits).expect("profile");
        let memo = ProfileMemo::default();
        let before = derivations();
        assert_eq!(memo.get_or_derive(limits, || Ok(profile)), Ok(profile));
        assert_eq!(
            memo.get_or_derive(limits, || panic!("memo derived twice")),
            Ok(profile)
        );
        assert_eq!(derivations(), before + 1);
        assert_eq!(memo.get_or_derive(other, || Ok(profile)), Ok(profile));
        assert_eq!(derivations(), before + 2);
        assert_eq!(
            memo.clone()
                .get_or_derive(limits, || panic!("clone derived again")),
            Ok(profile)
        );
    }
}
