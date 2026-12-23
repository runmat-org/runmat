use super::*;
use runmat_value::CellArray;

#[tokio::test]
async fn typed_execution_plan_covers_each_sequence_step() {
    super::super::ensure_value_classes_registered();
    let first = super::super::steps::structural_static_builtin("first".into())
        .await
        .unwrap();
    let second = super::super::steps::structural_static_builtin("second".into())
        .await
        .unwrap();
    let sequence = super::super::sequences::sequence(
        crate::builtins::common::test_support::builtin_arguments(vec![
            "sequence".into(),
            Value::Cell(CellArray::new(vec![first, second], 1, 2).unwrap()),
            Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap()),
            Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap()),
            Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap()),
        ]),
    )
    .await
    .unwrap();
    let plan = execution_plan_defaults(sequence.clone(), backend_cpu().await.unwrap())
        .await
        .unwrap();
    let plan = execution_plan_from_value("test", &plan).unwrap();
    assert_eq!(plan.steps.len(), 2);
}

#[tokio::test]
async fn execution_step_rejects_solver_options_for_another_procedure() {
    super::super::ensure_value_classes_registered();
    let static_step = super::super::steps::structural_static_builtin("static".into())
        .await
        .unwrap();
    let modal_step = super::super::steps::structural_modal_builtin("modal".into())
        .await
        .unwrap();
    let static_options = solver_defaults(static_step).await.unwrap();

    let error = execution_step(
        modal_step,
        backend_cpu().await.unwrap(),
        static_options,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    )
    .await
    .unwrap_err();

    assert!(error
        .to_string()
        .contains("solver options do not support the supplied procedure step"));
}

#[tokio::test]
async fn execution_step_strict_argument_selects_the_required_admission_policy() {
    super::super::ensure_value_classes_registered();
    let step = super::super::steps::structural_static_builtin("static".into())
        .await
        .unwrap();
    let options = solver_defaults(step.clone()).await.unwrap();
    let fallback = runmat_analysis_core::AcceleratorAdmissionPolicy::FallbackToCpu;
    let required = runmat_analysis_core::AcceleratorAdmissionPolicy::Required;
    // Omitting `strict` keeps three-argument calls working and selects the fallback.
    for (rest, expected) in [
        (Vec::new(), fallback),
        (vec![Value::Bool(false)], fallback),
        (vec![Value::Bool(true)], required),
    ] {
        let value = execution_step(
            step.clone(),
            backend_gpu().await.unwrap(),
            options.clone(),
            crate::builtins::common::test_support::builtin_arguments(rest),
        )
        .await
        .unwrap();
        let execution: AnalysisExecutionStep =
            object_payload("test", &value, EXECUTION_STEP_CLASS).unwrap();
        assert_eq!(execution.accelerator_admission, expected);
        assert_eq!(execution.backend, ComputeBackend::Gpu);
    }
    for rest in [
        vec![Value::String("yes".into())],
        vec![Value::Bool(true), Value::Bool(true)],
    ] {
        assert!(execution_step(
            step.clone(),
            backend_gpu().await.unwrap(),
            options.clone(),
            crate::builtins::common::test_support::builtin_arguments(rest),
        )
        .await
        .is_err());
    }
}

#[tokio::test]
async fn execution_plan_rejects_missing_sequence_steps() {
    super::super::ensure_value_classes_registered();
    let first = super::super::steps::structural_static_builtin("first".into())
        .await
        .unwrap();
    let second = super::super::steps::structural_static_builtin("second".into())
        .await
        .unwrap();
    let sequence = super::super::sequences::sequence(
        crate::builtins::common::test_support::builtin_arguments(vec![
            "sequence".into(),
            Value::Cell(CellArray::new(vec![first.clone(), second], 1, 2).unwrap()),
            Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap()),
            Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap()),
            Value::Cell(CellArray::new(Vec::new(), 0, 0).unwrap()),
        ]),
    )
    .await
    .unwrap();
    let first_options = solver_defaults(first.clone()).await.unwrap();
    let first_execution = execution_step(
        first,
        backend_cpu().await.unwrap(),
        first_options,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    )
    .await
    .unwrap();

    let error = execution_plan(sequence, first_execution).await.unwrap_err();
    assert!(error
        .to_string()
        .contains("exactly one entry for each sequence procedure step"));
}

#[test]
fn study_rejects_retired_string_execution_options() {
    for option in ["Backend", "Requirement", "FormulationRequirement"] {
        let error = super::super::modeling::StudyConstructorOptions::parse(
            crate::call::FunctionArgumentView::from_slice(&[
                Value::String(option.to_string().into()),
                Value::String("cpu".to_string().into()),
            ]),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("unsupported fea.study option"),
            "{option} should reject through the breaking typed boundary: {error}"
        );
    }
}
