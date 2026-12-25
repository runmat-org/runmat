use super::*;

#[test]
fn resource_ceiling_is_capacity_not_invalid_physics() {
    let model = runmat_analysis_fea::fixtures::fixture_model(
        runmat_analysis_fea::fixtures::FixtureId::StructuralTransientTet4Reference,
    );
    let context = OperationContext::new(None, None);
    for resource in [
        ResourcePlanningError::MemoryBudget {
            required_memory_bytes: 2,
            available_memory_bytes: 1,
            required_scratch_bytes: 0,
            available_scratch_bytes: 0,
        },
        ResourcePlanningError::CanonicalWireCapacity {
            required: 2,
            maximum: 1,
        },
        ResourcePlanningError::AccuracyCeiling {
            resource: "resident memory bytes",
            required: 2,
            maximum: 1,
        },
        ResourcePlanningError::ModalSubspaceCapacity {
            requested_mode_count: 4,
            admitted_subspace_dimension: 13,
        },
        ResourcePlanningError::ModalSolveCeiling {
            factorization_resident_bytes: 4,
            lobpcg_resident_bytes: 3,
            maximum: 2,
        },
    ] {
        let ceiling = map_fea_run_error(
            AnalysisOperation::Transient,
            &model,
            &context,
            FeaRunError::Resource(resource),
        );
        assert_eq!(ceiling.error_type, OperationErrorType::Capacity);
        assert_eq!(ceiling.error_code, "RM.FEA.RESOURCE_PLANNING_FAILED");
    }
    let invalid = map_fea_run_error(
        AnalysisOperation::Transient,
        &model,
        &context,
        FeaRunError::Resource(ResourcePlanningError::Invalid("bad facts".into())),
    );
    assert_eq!(invalid.error_type, OperationErrorType::Contract);
}

/// The message gives the memory in GB, so the exact bytes are in the details.
#[test]
fn a_memory_refusal_keeps_its_exact_bytes_in_the_details() {
    let model = runmat_analysis_fea::fixtures::fixture_model(
        runmat_analysis_fea::fixtures::FixtureId::StructuralTransientTet4Reference,
    );
    let refused = map_fea_run_error(
        AnalysisOperation::Transient,
        &model,
        &OperationContext::new(None, None),
        FeaRunError::Resource(ResourcePlanningError::AccuracyCeiling {
            resource: RESIDENT_MEMORY_RESOURCE,
            required: 11_274_721_281,
            maximum: 11_274_721_280,
        }),
    );
    assert!(
        refused.message.starts_with(
            "This study needs about 11.274721281 GB of memory, and this run can use 11.274721280 GB."
        ),
        "{}",
        refused.message
    );
    assert_eq!(refused.context["required_bytes"], "11274721281");
    assert_eq!(refused.context["maximum_bytes"], "11274721280");
}
