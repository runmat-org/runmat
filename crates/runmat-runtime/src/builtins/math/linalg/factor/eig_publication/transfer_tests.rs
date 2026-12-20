use super::*;
#[test]
fn host_bundle_retry_requires_immediate_typed_pre_effect_unsupported() {
    for mode in 0..3 {
        let cause = runmat_accelerate_api::ProviderExecutionError::from(
            runmat_accelerate_api::unsupported_provider_operation("not implemented"),
        );
        let cause = match mode {
            1 => cause.with_unproven_effects(),
            2 => cause.after_effect(),
            _ => cause,
        };
        let error = crate::runtime_error::with_provider_execution_source(
            eig_internal_error("transfer failed"),
            cause,
        );
        assert_eq!(is_pre_effect_unsupported(&error), mode == 0);
    }
    let spoof = build_runtime_error("unsupported")
        .with_identifier("RunMat:Unsupported")
        .build();
    assert!(!is_pre_effect_unsupported(&spoof));
    let resource = crate::context::host_allocation::host_allocation_runtime_error(
        None,
        "RunMat:eig:Allocation",
        "transfer denied",
        crate::context::host_allocation::HostAllocationError::Cancelled,
    );
    assert!(!is_pre_effect_unsupported(&resource));
}
