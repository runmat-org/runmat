//! Content digest of a semantic state whose payload is a shared nonlinear-solid history.
//!
//! `CanonicalSemanticState` has public fields, so a holder can replace its kind, topology or
//! payload after construction. The memo therefore stores the key it was derived from and is
//! reused only when that key still matches:
//!
//! - the state kind and topology digest are equal, and
//! - the payload is the same shared allocation (`Arc::ptr_eq`).
//!
//! The memo keeps its own reference to the payload. That reference keeps the allocation alive,
//! so a new payload cannot reuse its address. It also makes `Arc::get_mut` fail, and
//! `Arc::make_mut` copies to a new allocation, so the shared payload cannot change in place.
//! Any other change re-derives the digest. Other payload kinds are always re-derived.
use super::{CanonicalNonlinearSolidStatePayload, CanonicalSemanticStatePayload};
use runmat_analysis_core::StateKind;
use runmat_execution::Digest;
use std::sync::{Arc, OnceLock};

struct Key {
    kind: StateKind,
    topology_digest: Digest,
    payload: Arc<CanonicalNonlinearSolidStatePayload>,
    content_digest: Digest,
}

#[derive(Default)]
pub(super) struct StateContentMemo(OnceLock<Arc<Key>>);

impl StateContentMemo {
    pub(super) fn get_or_derive<E>(
        &self,
        kind: StateKind,
        topology_digest: Digest,
        payload: &CanonicalSemanticStatePayload,
        derive: impl FnOnce() -> Result<Digest, E>,
    ) -> Result<Digest, E> {
        let CanonicalSemanticStatePayload::NonlinearSolid { state } = payload else {
            return derive();
        };
        if let Some(key) = self.0.get() {
            if key.kind == kind
                && key.topology_digest == topology_digest
                && Arc::ptr_eq(&key.payload, state)
            {
                return Ok(key.content_digest);
            }
            crate::contracts::digest_memo::count_derivation();
            return derive();
        }
        crate::contracts::digest_memo::count_derivation();
        let content_digest = derive()?;
        let _ = self.0.set(Arc::new(Key {
            kind,
            topology_digest,
            payload: Arc::clone(state),
            content_digest,
        }));
        Ok(content_digest)
    }
}

impl Clone for StateContentMemo {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl PartialEq for StateContentMemo {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for StateContentMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StateContentMemo")
    }
}
