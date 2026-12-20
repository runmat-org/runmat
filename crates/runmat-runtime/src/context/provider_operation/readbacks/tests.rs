use super::*;
use crate::context::physical_test_support::OwnedPhysicalProvider;
use runmat_accelerate_api::{
    ProviderElementType, ProviderLayout, ProviderOperationFamily, ProviderOperationIdentity,
    ProviderRepresentation, ProviderResidency, ProviderStorage, ProviderWorkload,
};
use runmat_execution::ResourceBoundUnavailable;

#[test]
fn missing_produced_index_evidence_cannot_skip_finite_readback_admission() {
    let provider = Box::leak(Box::new(OwnedPhysicalProvider::new()));
    let output = ProviderRepresentation {
        element_type: ProviderElementType::F32,
        storage: ProviderStorage::DenseReal,
        layout: ProviderLayout::ColumnMajorContiguous,
        shape: vec![1, 1],
        residency: ProviderResidency::Device,
    };
    let query = ProviderFeasibilityQuery {
        operation: ProviderOperationIdentity::new("min"),
        family: ProviderOperationFamily::Reduction,
        inputs: vec![],
        outputs: vec![output.clone(), output],
        workload: ProviderWorkload::default(),
    };
    let request = ExactProviderOperation {
        provider,
        query: &query,
        semantic_operation: "min",
        variant: "missing_readback_fixture",
        domain_facts: runmat_execution::Digest::sha256(b"readback_fixture"),
        calibration_facts: None,
        host_scratch: ResourceByteBound::Known(0),
        provider_host_scratch: ResourceByteBound::Known(0),
        host_cpu_millicores: 1000,
        already_live_bytes: 0,
        readbacks: &[],
        produced_readback: Some(super::super::types::ExactProducedProviderReadback {
            output_index: 1,
            public_host_bytes: ResourceByteBound::Known(8),
            conversion_host_workspace: ResourceByteBound::Known(0),
        }),
        internal_input_stages: None,
        output_queue_slots: None,
        conditional_host_fallback: None,
        conditional_host_scratch: ResourceByteBound::Known(0),
        conditional_provider_upload: None,
        provider_host_mediated: false,
    };
    assert!(prepare_readbacks(&request, Some(8), None)
        .unwrap()
        .is_none());
    let error = match prepare_readbacks(&request, Some(8), Some(1024)) {
        Err(error) => error,
        Ok(_) => panic!("finite readback requires real physical evidence"),
    };
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);

    let source = runmat_execution::cancellation::CancellationSource::new();
    source.cancel(runmat_execution::CancellationReason::User);
    let runtime = crate::context::RuntimeContext::with_cancellation(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    );
    let error = match super::super::select_exact_provider_operation(Some(&runtime), request) {
        Err(error) => error,
        Ok(_) => panic!("cancelled route cannot become no-plan"),
    };
    assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
}

#[test]
fn provider_input_stage_overflow_is_a_resource_error_not_a_missing_selection() {
    let error = sum_resource_bounds(
        ResourceByteBound::Known(u64::MAX),
        ResourceByteBound::Known(1),
    )
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:ResourceOverflow")
    );
}

#[test]
fn provider_input_stage_unknown_never_becomes_zero() {
    let unknown = ResourceByteBound::Unavailable(ResourceBoundUnavailable::NoScratchBound);
    assert_eq!(sum_resource_bounds(16.into(), unknown).unwrap(), unknown);
}

#[test]
fn conditional_host_peak_is_maximum_of_sequential_branches() {
    assert_eq!(peak_resource_bounds(24.into(), 32.into()), 32.into());
    assert_eq!(peak_resource_bounds(40.into(), 32.into()), 40.into());
    let unknown = ResourceByteBound::Unavailable(ResourceBoundUnavailable::NoScratchBound);
    assert_eq!(peak_resource_bounds(40.into(), unknown), unknown);
}
