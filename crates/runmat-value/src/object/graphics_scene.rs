//! Nonportable candidate identity for one selected Figure scene.
//!
//! Issuing a candidate does not grant access to a scene. The Figure registry
//! admits it only while it is the exact current lease for that Figure. A
//! pending host event retains a strong lease, so a successor cannot acquire
//! the same identity through pointer reuse.

use crate::{ExactHostAllocationClaim, ExactHostAllocationPermit, ExactHostNumericAllocationError};
use runmat_execution::resource::ExactShared;

#[derive(Debug)]
struct SceneIdentity {
    figure: u32,
    _claim: Option<ExactHostAllocationClaim>,
}

#[derive(Clone, Debug)]
pub struct GraphicsSceneLease(ExactShared<SceneIdentity>);

impl GraphicsSceneLease {
    pub fn candidate(figure: u32) -> Self {
        Self(ExactShared::new(SceneIdentity {
            figure,
            _claim: None,
        }))
    }

    pub const fn candidate_bytes() -> usize {
        ExactShared::<SceneIdentity>::requested_bytes()
    }

    pub fn try_candidate_with_permit(
        figure: u32,
        permit: Option<&dyn ExactHostAllocationPermit>,
    ) -> Result<Self, ExactHostNumericAllocationError> {
        let claim = permit
            .map(|permit| permit.reserve_exact_claim(Self::candidate_bytes()))
            .transpose()?;
        ExactShared::try_new(SceneIdentity {
            figure,
            _claim: claim,
        })
        .map(Self)
        .map_err(|_| ExactHostNumericAllocationError::AllocationFailed)
    }

    pub fn figure(&self) -> u32 {
        self.0.get().figure
    }

    pub fn shares_lease(&self, other: &Self) -> bool {
        self.0.ptr_eq(&other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_scene_keeps_old_identity_alive_across_successor() {
        let selected = GraphicsSceneLease::candidate(7);
        let pending = selected.clone();
        let successor = GraphicsSceneLease::candidate(7);
        assert!(selected.shares_lease(&pending));
        assert!(!pending.shares_lease(&successor));
        assert_eq!(successor.figure(), 7);
        drop(selected);
        assert!(!pending.shares_lease(&successor));
    }
}
