use super::*;
use futures::executor::block_on;
use runmat_analysis_core::{
    AccuracyLimitAction, ErrorContributionKind, ObservationQuantity, RequiredAccuracyEvidence,
    UnavailableEvidencePolicy,
};
use runmat_value::CellArray;

fn registered() {
    super::super::ensure_value_classes_registered();
}

fn tip_criterion() -> Value {
    block_on(criterion(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("tip_mesh".into()),
            block_on(target_observation("tip_displacement".into())).unwrap(),
            block_on(policy::contribution_spatial()).unwrap(),
            block_on(tolerance_relative(Value::Num(0.01))).unwrap(),
            block_on(policy::evidence_convergence()).unwrap(),
            Value::Bool(true),
        ]),
    ))
    .unwrap()
}

fn ceiling(bytes: Value) -> BuiltinResult<Value> {
    block_on(resources(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(3.0),
            Value::Int(IntValue::U8(2)),
            Value::Num(100.0),
            Value::Num(600_000.0),
            bytes,
        ]),
    ))
}

#[test]
fn targets_preserve_typed_values_and_reject_empty_or_untyped_inputs() {
    registered();
    let observation = block_on(target_observation("tip_displacement".into())).unwrap();
    assert_eq!(
        from_typed_value::<AccuracyTarget>("test", TARGET_CLASS, &observation).unwrap(),
        AccuracyTarget::Observation(ObservationId("tip_displacement".into()))
    );
    assert!(block_on(target_observation("  ".into())).is_err());

    let stress = block_on(observation::quantity_von_mises_stress()).unwrap();
    let quantity = block_on(target_quantity(stress)).unwrap();
    assert_eq!(
        from_typed_value::<AccuracyTarget>("test", TARGET_CLASS, &quantity).unwrap(),
        AccuracyTarget::Quantity(ObservationQuantity::VonMisesStress)
    );
    assert!(block_on(target_quantity(Value::String("stress".into()))).is_err());

    for (value, expected) in [
        (
            block_on(target_numerical_result()),
            AccuracyTarget::NumericalResult,
        ),
        (block_on(target_global()), AccuracyTarget::GlobalEquilibrium),
        (
            block_on(target_interface()),
            AccuracyTarget::InterfaceClosure,
        ),
        (
            block_on(target_equivalence()),
            AccuracyTarget::ExecutionEquivalence,
        ),
    ] {
        let value = value.unwrap();
        assert_eq!(
            from_typed_value::<AccuracyTarget>("test", TARGET_CLASS, &value).unwrap(),
            expected
        );
    }
}

#[test]
fn tolerances_and_equivalence_store_finite_scalars_and_reject_non_numeric_inputs() {
    registered();
    let relative = block_on(tolerance_relative(Value::Int(IntValue::I8(1)))).unwrap();
    assert_eq!(
        from_typed_value::<AccuracyTolerance>("test", TOLERANCE_CLASS, &relative).unwrap(),
        AccuracyTolerance::Relative(1.0)
    );
    let displacement = block_on(observation::quantity_displacement()).unwrap();
    let absolute = block_on(tolerance_absolute(displacement, Value::Num(1e-4))).unwrap();
    assert_eq!(
        from_typed_value::<AccuracyTolerance>("test", TOLERANCE_CLASS, &absolute).unwrap(),
        AccuracyTolerance::Absolute {
            quantity: ObservationQuantity::Displacement,
            canonical_value: 1e-4,
        }
    );
    assert!(block_on(tolerance_relative(Value::Bool(true))).is_err());
    assert!(block_on(tolerance_relative(Value::Num(f64::NAN))).is_err());
    assert!(block_on(tolerance_absolute(
        Value::String("displacement".into()),
        Value::Num(1.0)
    ))
    .is_err());

    let deterministic = block_on(equivalence_deterministic()).unwrap();
    let relative = block_on(equivalence_relative(Value::Num(1e-10))).unwrap();
    let absolute = block_on(equivalence_absolute(Value::Num(1e-12))).unwrap();
    for (value, expected) in [
        (deterministic, NumericalEquivalencePolicy::Deterministic),
        (
            relative,
            NumericalEquivalencePolicy::RelativeTolerance(1e-10),
        ),
        (
            absolute,
            NumericalEquivalencePolicy::AbsoluteTolerance(1e-12),
        ),
    ] {
        assert_eq!(
            from_typed_value::<NumericalEquivalencePolicy>("test", EQUIVALENCE_CLASS, &value)
                .unwrap(),
            expected
        );
    }
    assert!(block_on(equivalence_relative(Value::String("1e-10".into()))).is_err());
}

#[test]
fn object_layer_restores_absent_nullable_fields_and_wire_decode_stays_strict() {
    registered();
    for resident in [Some(4096), None] {
        let mut plan = AccuracyPlan::baseline("bracket.accuracy");
        plan.resources.maximum_resident_bytes = resident;
        let value = serializable_to_object("test", &ERROR_INTERNAL, PLAN_CLASS, &plan).unwrap();
        assert_eq!(
            object_payload::<AccuracyPlan>("test", &value, PLAN_CLASS).unwrap(),
            plan
        );
        let value =
            serializable_to_object("test", &ERROR_INTERNAL, RESOURCES_CLASS, &plan.resources)
                .unwrap();
        assert_eq!(
            object_payload::<AccuracyResourceCeiling>("test", &value, RESOURCES_CLASS).unwrap(),
            plan.resources
        );
    }
    // Wire decode keeps rejecting an omitted resident-byte ceiling.
    let mut wire =
        serde_json::to_value(AccuracyPlan::baseline("bracket.accuracy").resources).unwrap();
    wire.as_object_mut()
        .unwrap()
        .remove("maximum_resident_bytes");
    let err = serde_json::from_value::<AccuracyResourceCeiling>(wire.clone()).unwrap_err();
    assert!(err
        .to_string()
        .contains("missing field `maximum_resident_bytes`"));
    // A required non-nullable property absent from an object is still rejected as missing.
    wire.as_object_mut().unwrap().remove("maximum_samples");
    let err = serde_json::from_value::<AccuracyResourceCeiling>(wire).unwrap_err();
    assert!(
        err.to_string().contains("missing field `maximum_samples`"),
        "{err}"
    );
}

#[test]
fn resource_ceilings_stay_exact_within_the_wire_bound_and_reject_invalid_counts() {
    registered();
    let max = runmat_types::wire_integer::MAX_WIRE_INTEGER;
    let value = ceiling(Value::Int(IntValue::U64(max))).unwrap();
    let ceiling_value: AccuracyResourceCeiling =
        object_payload("test", &value, RESOURCES_CLASS).unwrap();
    assert_eq!(ceiling_value.maximum_resident_bytes, Some(max));
    assert_eq!(ceiling_value.maximum_solver_tightenings, 2);
    assert_eq!(ceiling_value.maximum_wall_time_milliseconds, 600_000);
    assert_eq!(
        ceiling(Value::Num(1024.0))
            .and_then(|value| object_payload::<AccuracyResourceCeiling>(
                "test",
                &value,
                RESOURCES_CLASS
            ))
            .unwrap()
            .maximum_resident_bytes,
        Some(1024)
    );
    let unbounded = ceiling(empty_double_value()).unwrap();
    let unbounded: AccuracyResourceCeiling =
        object_payload("test", &unbounded, RESOURCES_CLASS).unwrap();
    assert_eq!(unbounded.maximum_resident_bytes, None);
    assert!(ceiling(Value::Int(IntValue::U64(max + 1))).is_err());
    assert!(ceiling(Value::Int(IntValue::U64(u64::MAX))).is_err());
    assert!(ceiling(Value::Num((max + 1) as f64)).is_err());
    assert!(ceiling(Value::Num(-1.0)).is_err());
    assert!(ceiling(Value::Num(2.5)).is_err());
    assert!(block_on(resources(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num((max + 1) as f64),
            Value::Num(0.0),
            Value::Num(0.0),
            Value::Num(0.0),
            Value::Num(1.0),
        ])
    ))
    .is_err());
    assert!(block_on(resources(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)])
    ))
    .is_err());
}

#[test]
fn criterion_requires_typed_policies_and_a_logical_mandatory_flag() {
    registered();
    let value = tip_criterion();
    let criterion_value: AccuracyCriterion =
        object_payload("test", &value, CRITERION_CLASS).unwrap();
    assert_eq!(criterion_value.criterion_id, "tip_mesh");
    assert_eq!(
        criterion_value.contribution,
        ErrorContributionKind::SpatialDiscretization
    );
    assert_eq!(
        criterion_value.evidence,
        RequiredAccuracyEvidence::ConvergenceStudy
    );
    assert!(criterion_value.mandatory);

    let numeric_flag = block_on(criterion(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("tip_mesh".into()),
            block_on(target_global()).unwrap(),
            block_on(policy::contribution_algebraic()).unwrap(),
            block_on(tolerance_relative(Value::Num(1e-8))).unwrap(),
            block_on(policy::evidence_residual()).unwrap(),
            Value::Num(1.0),
        ]),
    ));
    assert!(numeric_flag.unwrap_err().to_string().contains("logical"));
    assert!(block_on(criterion(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            "tip_mesh".into()
        )])
    ))
    .is_err());
}

#[test]
fn plans_accept_criteria_cells_and_round_trip_portably() {
    registered();
    let criteria = Value::Cell(CellArray::new(vec![tip_criterion()], 1, 1).unwrap());
    let value = block_on(plan(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("static_acceptance".into()),
            criteria,
            block_on(policy::unavailable_fail()).unwrap(),
            block_on(policy::limit_refine()).unwrap(),
            block_on(equivalence_relative(Value::Num(1e-12))).unwrap(),
            ceiling(Value::Num(2e9)).unwrap(),
        ]),
    ))
    .unwrap();
    let encoded = crate::execution::value_codec::encode_inline_value(&value).unwrap();
    let decoded = crate::execution::value_codec::decode_inline_value(&encoded).unwrap();
    let plan_value = accuracy_plan("test", &decoded).unwrap();
    assert_eq!(plan_value.accuracy_plan_id.0, "static_acceptance");
    assert_eq!(plan_value.criteria.len(), 1);
    assert_eq!(
        plan_value.unavailable_evidence,
        UnavailableEvidencePolicy::Fail
    );
    assert_eq!(plan_value.exceeded_limit, AccuracyLimitAction::Refine);
    assert!(block_on(plan(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String("p".into())])
    ))
    .is_err());
}

#[test]
fn baseline_matches_the_core_baseline() {
    registered();
    let value = block_on(baseline_plan("bracket.accuracy".into())).unwrap();
    assert_eq!(
        accuracy_plan("test", &value).unwrap(),
        AccuracyPlan::baseline("bracket.accuracy")
    );
    assert!(block_on(baseline_plan(String::new())).is_err());
}
