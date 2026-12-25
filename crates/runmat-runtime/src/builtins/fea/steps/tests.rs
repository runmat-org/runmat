use super::*;
use crate::builtins::fea::test_support::load_stl_fixture;
use futures::executor::block_on;

fn step_id(value: &str) -> Value {
    Value::String(value.into())
}

#[test]
fn concrete_step_constructors_cover_every_current_family_and_procedure() {
    let steps = [
        (
            block_on(structural_static_builtin(step_id("structural_static"))).unwrap(),
            FEA_STRUCTURAL_STEP_CLASS,
            AnalysisProcedure::Static,
        ),
        (
            block_on(structural_modal_builtin(step_id("structural_modal"))).unwrap(),
            FEA_STRUCTURAL_STEP_CLASS,
            AnalysisProcedure::ModalExtraction,
        ),
        (
            block_on(structural_harmonic_builtin(step_id("structural_harmonic"))).unwrap(),
            FEA_STRUCTURAL_STEP_CLASS,
            AnalysisProcedure::HarmonicResponse,
        ),
        (
            block_on(structural_transient_builtin(step_id(
                "structural_transient",
            )))
            .unwrap(),
            FEA_STRUCTURAL_STEP_CLASS,
            AnalysisProcedure::TransientResponse,
        ),
        (
            block_on(structural_nonlinear_builtin(step_id(
                "structural_nonlinear",
            )))
            .unwrap(),
            FEA_STRUCTURAL_STEP_CLASS,
            AnalysisProcedure::Nonlinear,
        ),
        (
            block_on(thermal_steady_builtin(step_id("thermal_steady"))).unwrap(),
            FEA_THERMAL_STEP_CLASS,
            AnalysisProcedure::Static,
        ),
        (
            block_on(thermal_transient_builtin(step_id("thermal"))).unwrap(),
            FEA_THERMAL_STEP_CLASS,
            AnalysisProcedure::TransientResponse,
        ),
        (
            block_on(electromagnetic_harmonic_builtin(step_id("em"))).unwrap(),
            FEA_ELECTROMAGNETIC_STEP_CLASS,
            AnalysisProcedure::HarmonicResponse,
        ),
        (
            block_on(acoustic_harmonic_builtin(step_id("acoustic"))).unwrap(),
            FEA_ACOUSTIC_STEP_CLASS,
            AnalysisProcedure::HarmonicResponse,
        ),
        (
            block_on(fluid_steady_builtin(step_id("fluid_steady"))).unwrap(),
            FEA_FLUID_STEP_CLASS,
            AnalysisProcedure::Static,
        ),
        (
            block_on(fluid_transient_builtin(step_id("fluid_transient"))).unwrap(),
            FEA_FLUID_STEP_CLASS,
            AnalysisProcedure::TransientResponse,
        ),
        (
            block_on(thermomechanical_transient_builtin(step_id(
                "thermomechanical",
            )))
            .unwrap(),
            FEA_THERMOMECHANICAL_STEP_CLASS,
            AnalysisProcedure::TransientResponse,
        ),
        (
            block_on(electrothermal_transient_builtin(step_id(
                "electrothermal_transient",
            )))
            .unwrap(),
            FEA_ELECTROTHERMAL_STEP_CLASS,
            AnalysisProcedure::TransientResponse,
        ),
        (
            block_on(electrothermal_nonlinear_builtin(step_id(
                "electrothermal_nonlinear",
            )))
            .unwrap(),
            FEA_ELECTROTHERMAL_STEP_CLASS,
            AnalysisProcedure::Nonlinear,
        ),
        (
            block_on(conjugate_heat_transfer_steady_builtin(step_id(
                "cht_steady",
            )))
            .unwrap(),
            FEA_CONJUGATE_HEAT_TRANSFER_STEP_CLASS,
            AnalysisProcedure::Static,
        ),
        (
            block_on(conjugate_heat_transfer_transient_builtin(step_id(
                "cht_transient",
            )))
            .unwrap(),
            FEA_CONJUGATE_HEAT_TRANSFER_STEP_CLASS,
            AnalysisProcedure::TransientResponse,
        ),
        (
            block_on(fluid_structure_transient_builtin(step_id("fsi"))).unwrap(),
            FEA_FLUID_STRUCTURE_STEP_CLASS,
            AnalysisProcedure::TransientResponse,
        ),
    ];

    for (value, class_name, procedure) in steps {
        let step: ProcedureStep = object_payload("fea.typedStep.test", &value, class_name).unwrap();
        assert_eq!(step.procedure, procedure);
        assert_eq!(step.solution_space, SolutionSpace::Direct);
        require_step_class("fea.typedStep.test", class_name, &step).unwrap();
        let encoded = crate::execution::value_codec::encode_inline_value(&value).unwrap();
        assert_eq!(
            crate::execution::value_codec::decode_inline_value(&encoded).unwrap(),
            value
        );
    }
}

#[test]
fn model_composition_accepts_concrete_steps_and_rejects_mislabeled_steps() {
    let tmp = tempfile::TempDir::new().unwrap();
    let geometry = load_stl_fixture(&tmp.path().join("part.stl"), 1.0);
    let step = block_on(structural_static_builtin(step_id("static"))).unwrap();
    let model = create_model_object_from_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("model".into()),
            geometry.clone(),
            Value::String("Steps".into()),
            step.clone(),
        ]),
    )
    .expect("concrete step should compose");
    let model: AnalysisModel = object_payload(MODEL_NAME, &model, FEA_MODEL_CLASS).unwrap();
    assert_eq!(model.sequence.steps.len(), 1);
    assert_eq!(model.sequence.steps[0].procedure, AnalysisProcedure::Static);

    let Value::Object(mut mislabeled) = step else {
        unreachable!("step constructor returned an object")
    };
    mislabeled = crate::builtins::common::test_support::reclassify_object_unbounded(
        &mislabeled,
        FEA_THERMAL_STEP_CLASS,
    );
    let error = create_model_object_from_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("mislabeled".into()),
            geometry,
            Value::String("Steps".into()),
            Value::Object(mislabeled),
        ]),
    )
    .expect_err("family-mismatched class must reject");
    assert!(error.message().contains("procedure step belongs to"));
}

#[test]
fn step_classes_register_only_their_supported_methods() {
    ensure_fea_classes_registered();
    for (class_name, method) in [
        (FEA_STRUCTURAL_STEP_CLASS, "static"),
        (FEA_STRUCTURAL_STEP_CLASS, "modal"),
        (FEA_STRUCTURAL_STEP_CLASS, "harmonic"),
        (FEA_THERMAL_STEP_CLASS, "transient"),
        (FEA_ELECTROMAGNETIC_STEP_CLASS, "harmonic"),
        (FEA_ACOUSTIC_STEP_CLASS, "harmonic"),
        (FEA_FLUID_STEP_CLASS, "steadyState"),
        (FEA_THERMOMECHANICAL_STEP_CLASS, "transient"),
        (FEA_ELECTROTHERMAL_STEP_CLASS, "nonlinear"),
        (FEA_CONJUGATE_HEAT_TRANSFER_STEP_CLASS, "steadyState"),
        (FEA_FLUID_STRUCTURE_STEP_CLASS, "transient"),
    ] {
        let (registered, owner) = crate::class_registry::lookup_method(
            &runmat_types::ClassIdentity::from(class_name),
            &runmat_types::MethodName::from(method),
        )
        .unwrap_or_else(|| panic!("missing {class_name}.{method}"));
        assert_eq!(owner.display_name(), class_name);
        assert!(registered.is_static);
    }
    assert!(crate::class_registry::lookup_method(
        &runmat_types::ClassIdentity::from(FEA_THERMAL_STEP_CLASS),
        &runmat_types::MethodName::from("static")
    )
    .is_none());
}
