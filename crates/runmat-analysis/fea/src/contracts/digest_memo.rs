//! Digest of an immutable contract, derived once and carried with the value.
//!
//! A large contract (a nonlinear block with its accepted point history, for example) is
//! validated many times on its way to publication. Deriving its digest each time re-encodes
//! the whole contract. The owner keeps a `DigestMemo` next to its content instead:
//!
//! - The owner fills the memo when it builds or freezes the content, and gives no `&mut`
//!   access to that content afterward. The memo therefore always holds the digest of the
//!   content it sits beside.
//! - A decoded value starts with an empty memo. Its first validation derives the digest from
//!   the decoded content, so a changed payload is still refused.
//! - Cloning copies the memo with the content. Equality, encoding and decoding ignore it.
use runmat_execution::Digest;
use std::sync::OnceLock;

#[derive(Default)]
pub struct DigestMemo(OnceLock<Digest>);

impl DigestMemo {
    /// The held digest, or `derive()` stored for later calls.
    pub fn get_or_derive<E>(
        &self,
        derive: impl FnOnce() -> Result<Digest, E>,
    ) -> Result<Digest, E> {
        if let Some(digest) = self.0.get() {
            return Ok(*digest);
        }
        count_derivation();
        let digest = derive()?;
        Ok(*self.0.get_or_init(|| digest))
    }
}

impl Clone for DigestMemo {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl PartialEq for DigestMemo {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for DigestMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DigestMemo")
    }
}

#[cfg(test)]
thread_local! {
    static DERIVATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Records one memoized derivation on this thread (tests only).
pub fn count_derivation() {
    #[cfg(test)]
    DERIVATIONS.with(|count| count.set(count.get() + 1));
}

/// Memoized derivations on this thread so far (tests only).
#[cfg(test)]
pub fn derivations() -> u64 {
    DERIVATIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_once_and_keeps_the_first_digest() {
        let memo = DigestMemo::default();
        let before = derivations();
        let first = memo
            .get_or_derive(|| Ok::<_, ()>(Digest::sha256(b"content")))
            .unwrap();
        let second = memo
            .get_or_derive(|| -> Result<Digest, ()> { panic!("memo derived twice") })
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(derivations(), before + 1);
        assert_eq!(memo.clone().get_or_derive(|| Err(())), Ok(first));
        assert!(DigestMemo::default().get_or_derive(|| Err(())).is_err());
    }
}
