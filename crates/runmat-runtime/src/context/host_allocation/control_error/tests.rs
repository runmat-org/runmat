use super::{host_allocation_runtime_error, HostAllocationError, RuntimeContext};
use crate::context::host_effect::HostEffectAllocationError;
use crate::execution::{ExecutionServiceError, RuntimeExecutionService};
use runmat_value::ExactHostNumericAllocationError;
use std::error::Error;
use std::rc::Rc;

#[test]
fn control_failures_keep_typed_disposition_and_ordinary_failures_keep_domain() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    runtime.set_error_namespace("LeaseScope");

    for source in [
        HostAllocationError::Cancelled,
        HostAllocationError::Resource(HostEffectAllocationError::Cancelled),
    ] {
        for error in [
            host_allocation_runtime_error(
                Some(&runtime),
                "RunMat:Workspace:RetainedValue",
                "retained value admission failed",
                source,
            ),
            crate::builtin::builtin_control_error(
                Some(&runtime.cancellation_context()),
                "lease_probe",
                source,
            ),
        ] {
            assert_eq!(error.identifier(), Some("LeaseScope:Cancelled"));
            assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
            assert!(matches!(
                error
                    .source()
                    .and_then(|cause| cause.downcast_ref::<ExecutionServiceError>()),
                Some(ExecutionServiceError::Cancelled)
            ));
        }
    }

    for source in [
        HostAllocationError::StaleAuthority,
        HostAllocationError::MissingManagedOwner,
        HostAllocationError::Resource(HostEffectAllocationError::Revoked),
        HostAllocationError::Resource(HostEffectAllocationError::InvalidInvocation),
    ] {
        for error in [
            host_allocation_runtime_error(
                Some(&runtime),
                "RunMat:Workspace:RetainedValue",
                "retained value authority changed",
                source,
            ),
            crate::builtin::builtin_control_error(
                Some(&runtime.cancellation_context()),
                "lease_probe",
                source,
            ),
        ] {
            assert_eq!(
                error.identifier(),
                Some("RunMat:parallel:InfrastructureFailure")
            );
            assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
            assert!(matches!(
                error
                    .source()
                    .and_then(|cause| cause.downcast_ref::<ExecutionServiceError>()),
                Some(ExecutionServiceError::Infrastructure(_))
            ));
        }
    }

    for source in [
        HostAllocationError::Resource(HostEffectAllocationError::ExceedsCapacity),
        HostAllocationError::Numeric(ExactHostNumericAllocationError::AllocationFailed),
    ] {
        let error = host_allocation_runtime_error(
            Some(&runtime),
            "RunMat:Workspace:RetainedValue",
            "retained value admission failed",
            source,
        );
        assert_eq!(error.identifier(), Some("RunMat:Workspace:RetainedValue"));
        assert_eq!(error.gpu_gather_retry(), crate::GpuGatherRetry::Never);
        assert_eq!(
            error
                .source()
                .and_then(|cause| cause.downcast_ref::<HostAllocationError>()),
            Some(&source)
        );
    }
}
