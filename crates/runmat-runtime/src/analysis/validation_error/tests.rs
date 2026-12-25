use super::*;
#[test]
fn dependency_capacity_diagnostics_preserve_typed_budget_and_model_context() {
    let model = runmat_analysis_fea::fixtures::fixture_model(
        runmat_analysis_fea::fixtures::FixtureId::CantileverLinearStatic,
    );
    let context =
        OperationContext::new(Some("graph-capacity".into()), Some("request-graph".into()));
    let error = map_validate_error(
        AnalysisValidationError::DependencyGraphResourceLimit {
            requested_bytes: 4096,
            maximum_bytes: 4095,
        },
        &model,
        &context,
    );
    assert_eq!(error.error_type, OperationErrorType::Capacity);
    assert_eq!(
        error.error_code,
        "RM.FEA.VALIDATE.DEPENDENCY_GRAPH_RESOURCE_LIMIT"
    );
    assert_eq!(error.context["requested_bytes"], "4096");
    assert_eq!(error.context["maximum_bytes"], "4095");
    assert_eq!(error.context["analysis_model_id"], model.model_id.0);
    assert!(!error.retryable);
    let overflow = map_validate_error(
        AnalysisValidationError::DependencyGraphResourceOverflow,
        &model,
        &context,
    );
    assert_eq!(overflow.error_type, OperationErrorType::Capacity);
    assert_eq!(
        overflow.error_code,
        "RM.FEA.VALIDATE.DEPENDENCY_GRAPH_RESOURCE_OVERFLOW"
    );
    let legacy = map_validate_error(AnalysisValidationError::MissingMaterials, &model, &context);
    assert_eq!(legacy.error_type, OperationErrorType::Validation);
    assert_eq!(legacy.error_code, "RM.FEA.VALIDATE.MISSING_MATERIALS");
}
