//! Retain a covariance verifier's decision for one immutable matrix.

use super::{
    ExactHostAllocationPermit, ExactHostNumericAllocationError, ExactShared, SharedNativePayload,
    SharedNativeState,
};
use crate::{Tensor, Value};
use std::any::TypeId;
use std::sync::OnceLock;

#[derive(Debug)]
struct Evidence {
    source: Tensor,
    issuer: TypeId,
}

/// A typed issuer attaches its verified covariance allocation and shape.
/// The source alias requires copy-on-write for later changes to its data.
#[derive(Clone, Debug)]
pub struct PortfolioCovarianceCertificate(SharedNativeState<Evidence>);

impl PortfolioCovarianceCertificate {
    /// Callers must complete their verifier before issuing this evidence.
    /// Consumers recognize only evidence issued by their private type.
    pub fn try_new<Issuer: 'static>(
        source: &Tensor,
    ) -> Result<Self, ExactHostNumericAllocationError> {
        let value = Evidence {
            source: source.clone(),
            issuer: TypeId::of::<Issuer>(),
        };
        ExactShared::try_new(SharedNativePayload {
            value,
            claim: OnceLock::new(),
        })
        .map(SharedNativeState)
        .map(Self)
        .map_err(|_| ExactHostNumericAllocationError::AllocationFailed)
    }

    pub fn applies_to<Issuer: 'static>(&self, candidate: &Tensor) -> bool {
        self.0.get().issuer == TypeId::of::<Issuer>() && self.shares_source(candidate)
    }

    fn shares_source(&self, candidate: &Tensor) -> bool {
        let source = &self.0.get().source;
        source.shape() == candidate.shape()
            && source
                .host_buffer()
                .shares_allocation_with(candidate.host_buffer())
    }

    pub(in crate::object) fn binds_property(&self, property: Option<&Value>) -> bool {
        matches!(property, Some(Value::Tensor(candidate)) if self.shares_source(candidate))
    }

    /// The source allocation is already reachable through AssetCovar;
    /// only the retained certificate control block charges additional bytes.
    pub fn unclaimed_quote(&self) -> (usize, usize) {
        if self.0.has_retained_claim() {
            (0, 0)
        } else {
            (
                ExactShared::<SharedNativePayload<Evidence>>::requested_bytes(),
                1,
            )
        }
    }

    pub(in crate::object) fn try_admit(
        &self,
        permit: &dyn ExactHostAllocationPermit,
    ) -> Result<(), ExactHostNumericAllocationError> {
        self.0.try_admit_exact(0, permit)
    }
}

#[derive(Clone, Debug, Default)]
pub(in crate::object) struct AuthoredPortfolioState(pub Option<PortfolioCovarianceCertificate>);

impl PartialEq for AuthoredPortfolioState {
    fn eq(&self, _other: &Self) -> bool {
        // A numerical certificate changes admission, not Portfolio's value.
        true
    }
}
