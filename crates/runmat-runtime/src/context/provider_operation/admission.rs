//! Typed applicability versus closed resource refusal, independent of receipts.
use crate::{build_runtime_error, BuiltinResult};
use runmat_accelerate_api::{ProviderFeasibility, ProviderRejectionCode, ProviderResourceEstimate};
use runmat_execution::{ProviderResourceSnapshot, ResourceAdmissionError};

pub(super) fn finite_budget(snapshot: &ProviderResourceSnapshot, host_budget: Option<u64>) -> bool {
    host_budget.is_some()
        || snapshot.capacity_bytes.is_some()
        || snapshot.scratch_available_bytes.is_some()
        || snapshot.queue_limit.is_some()
}

pub(super) fn require_queue_bound(
    snapshot: &ProviderResourceSnapshot,
    bound: Option<u32>,
) -> BuiltinResult<()> {
    if bound.is_none() && snapshot.queue_limit.is_some() {
        return Err(build_runtime_error(
            "provider operation has no physical queue demand under a finite queue budget",
        )
        .with_identifier("RunMat:Placement:InsufficientResourceEvidence")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build());
    }
    Ok(())
}

pub(super) fn estimate(
    feasibility: ProviderFeasibility,
    snapshot: &ProviderResourceSnapshot,
    host_budget: Option<u64>,
) -> BuiltinResult<Option<ProviderResourceEstimate>> {
    use ProviderRejectionCode as Code;
    match feasibility {
        ProviderFeasibility::Supported { estimate } => {
            validate_live(snapshot)?;
            Ok(Some(estimate))
        }
        ProviderFeasibility::Rejected { rejection } => {
            let identifier = match rejection.code {
                Code::UnsupportedOperation
                | Code::UnsupportedElementType
                | Code::UnsupportedStorage
                | Code::UnsupportedLayout
                | Code::UnsupportedRank
                | Code::InvalidShape => {
                    // None means no placement receipt, not no provider attempt:
                    // legacy callers still invoke their operation-owned hook.
                    validate_live(snapshot)?;
                    if !finite_budget(snapshot, host_budget) {
                        return Ok(None);
                    }
                    "RunMat:Placement:InsufficientResourceEvidence"
                }
                Code::ResourceLimit | Code::ProviderUnavailable => {
                    "RunMat:Placement:NoLegalCandidate"
                }
                Code::UnknownResourceEstimate => {
                    validate_live(snapshot)?;
                    if !finite_budget(snapshot, host_budget) {
                        return Ok(None);
                    }
                    "RunMat:Placement:InsufficientResourceEvidence"
                }
            };
            Err(
                build_runtime_error(format!("provider operation admission refused: {rejection}"))
                    .with_identifier(identifier)
                    .with_source(rejection)
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build(),
            )
        }
    }
}

pub(super) fn validate_live(snapshot: &ProviderResourceSnapshot) -> BuiltinResult<()> {
    snapshot
        .validate_typed()
        .map_err(|cause| super::resource_error(ResourceAdmissionError::InvalidSnapshot(cause)))?;
    if snapshot.lost {
        return Err(super::resource_error(
            ResourceAdmissionError::UnavailableProvider,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
