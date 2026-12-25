use std::sync::Once;

use runmat_analysis_core::{
    AccuracyCriterion, AccuracyPlan, AccuracyPlanId, AccuracyResourceCeiling, AccuracyTarget,
    AccuracyTolerance, NumericalEquivalencePolicy, ObservationId,
};

use super::*;
use crate::builtins::fea::study_policies::{accuracy as policy, observation};
use crate::builtins::fea::study_values::{
    from_typed_value, nonempty_id, object_or_cell, register_immutable_runtime_classes,
    register_immutable_schemas, to_typed_value, ImmutableStudyClass, VALUE_FIELD,
};

use runmat_builtins::fea_contract::policy_types::classes;

pub(super) const TARGET_CLASS: &str = classes::ACCURACY_TARGET.display_name();
pub(super) const TOLERANCE_CLASS: &str = classes::ACCURACY_TOLERANCE.display_name();
pub(super) const EQUIVALENCE_CLASS: &str = classes::NUMERICAL_EQUIVALENCE_POLICY.display_name();
pub(super) const RESOURCES_CLASS: &str = classes::ACCURACY_RESOURCE_CEILING.display_name();
pub(super) const CRITERION_CLASS: &str = classes::ACCURACY_CRITERION.display_name();
pub(super) const PLAN_CLASS: &str = classes::ACCURACY_PLAN.display_name();

const RESOURCES_FIELDS: &[&str] = &[
    "maximum_refinement_cycles",
    "maximum_solver_tightenings",
    "maximum_samples",
    "maximum_wall_time_milliseconds",
    "maximum_resident_bytes",
];
const CRITERION_FIELDS: &[&str] = &[
    "criterion_id",
    "target",
    "contribution",
    "tolerance",
    "evidence",
    "mandatory",
];
const PLAN_FIELDS: &[&str] = &[
    "accuracy_plan_id",
    "criteria",
    "unavailable_evidence",
    "exceeded_limit",
    "equivalence",
    "resources",
];

#[runtime_builtin(
    name = "fea.AccuracyTarget.observation",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn target_observation(id: String) -> BuiltinResult<Value> {
    const NAME: &str = "fea.AccuracyTarget.observation";
    to_typed_value(
        NAME,
        TARGET_CLASS,
        AccuracyTarget::Observation(ObservationId(nonempty_id(NAME, "observation id", id)?)),
    )
}
#[runtime_builtin(
    name = "fea.AccuracyTarget.quantity",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn target_quantity(quantity: Value) -> BuiltinResult<Value> {
    const NAME: &str = "fea.AccuracyTarget.quantity";
    to_typed_value(
        NAME,
        TARGET_CLASS,
        AccuracyTarget::Quantity(observation::quantity(NAME, &quantity)?),
    )
}

macro_rules! no_arg_target {
    ($function:ident, $name:literal, $value:expr) => {
        #[runtime_builtin(name = $name, binding_variant = "default", builtin_path = "crate::builtins::fea::accuracy")]
        pub async fn $function() -> BuiltinResult<Value> { to_typed_value($name, TARGET_CLASS, $value) }
    };
}
no_arg_target!(
    target_numerical_result,
    "fea.AccuracyTarget.numericalResult",
    AccuracyTarget::NumericalResult
);
no_arg_target!(
    target_global,
    "fea.AccuracyTarget.globalEquilibrium",
    AccuracyTarget::GlobalEquilibrium
);
no_arg_target!(
    target_interface,
    "fea.AccuracyTarget.interfaceClosure",
    AccuracyTarget::InterfaceClosure
);
no_arg_target!(
    target_equivalence,
    "fea.AccuracyTarget.executionEquivalence",
    AccuracyTarget::ExecutionEquivalence
);

#[runtime_builtin(
    name = "fea.AccuracyTolerance.relative",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn tolerance_relative(value: Value) -> BuiltinResult<Value> {
    const NAME: &str = "fea.AccuracyTolerance.relative";
    to_typed_value(
        NAME,
        TOLERANCE_CLASS,
        AccuracyTolerance::Relative(values::finite_numeric_scalar(NAME, &value, "value")?),
    )
}
#[runtime_builtin(
    name = "fea.AccuracyTolerance.absolute",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn tolerance_absolute(quantity: Value, value: Value) -> BuiltinResult<Value> {
    const NAME: &str = "fea.AccuracyTolerance.absolute";
    to_typed_value(
        NAME,
        TOLERANCE_CLASS,
        AccuracyTolerance::Absolute {
            quantity: observation::quantity(NAME, &quantity)?,
            canonical_value: values::finite_numeric_scalar(NAME, &value, "canonicalValue")?,
        },
    )
}

#[runtime_builtin(
    name = "fea.NumericalEquivalencePolicy.deterministic",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn equivalence_deterministic() -> BuiltinResult<Value> {
    to_typed_value(
        "fea.NumericalEquivalencePolicy.deterministic",
        EQUIVALENCE_CLASS,
        NumericalEquivalencePolicy::Deterministic,
    )
}
#[runtime_builtin(
    name = "fea.NumericalEquivalencePolicy.relativeTolerance",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn equivalence_relative(value: Value) -> BuiltinResult<Value> {
    const NAME: &str = "fea.NumericalEquivalencePolicy.relativeTolerance";
    to_typed_value(
        NAME,
        EQUIVALENCE_CLASS,
        NumericalEquivalencePolicy::RelativeTolerance(values::finite_numeric_scalar(
            NAME, &value, "value",
        )?),
    )
}
#[runtime_builtin(
    name = "fea.NumericalEquivalencePolicy.absoluteTolerance",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn equivalence_absolute(value: Value) -> BuiltinResult<Value> {
    const NAME: &str = "fea.NumericalEquivalencePolicy.absoluteTolerance";
    to_typed_value(
        NAME,
        EQUIVALENCE_CLASS,
        NumericalEquivalencePolicy::AbsoluteTolerance(values::finite_numeric_scalar(
            NAME, &value, "value",
        )?),
    )
}

#[runtime_builtin(
    name = "fea.AccuracyResourceCeiling.new",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn resources(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    const NAME: &str = "fea.AccuracyResourceCeiling.new";
    if args.len() != 5 {
        return Err(builtin_error(
            NAME,
            &ERROR_INPUT,
            "expected five resource ceilings",
        ));
    }
    let ceiling = AccuracyResourceCeiling {
        maximum_refinement_cycles: usize_from_value(NAME, &args[0])?,
        maximum_solver_tightenings: usize_from_value(NAME, &args[1])?,
        maximum_samples: usize_from_value(NAME, &args[2])?,
        maximum_wall_time_milliseconds: u64::try_from(usize_from_value(NAME, &args[3])?)
            .map_err(|_| builtin_error(NAME, &ERROR_INPUT, "wall-time ceiling exceeds u64"))?,
        // `[]` authors "no resident-byte limit" (placement still applies machine capacity).
        maximum_resident_bytes: if matches!(&args[4], Value::Tensor(tensor) if tensor.is_empty()) {
            None
        } else {
            Some(
                u64::try_from(usize_from_value(NAME, &args[4])?).map_err(|_| {
                    builtin_error(NAME, &ERROR_INPUT, "resident-byte ceiling exceeds u64")
                })?,
            )
        },
    };
    serializable_to_object(NAME, &ERROR_INTERNAL, RESOURCES_CLASS, &ceiling)
}

#[runtime_builtin(
    name = "fea.AccuracyCriterion.new",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn criterion(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    const NAME: &str = "fea.AccuracyCriterion.new";
    if args.len() != 6 {
        return Err(builtin_error(
            NAME,
            &ERROR_INPUT,
            "expected id, target, contribution, tolerance, evidence, and mandatory",
        ));
    }
    serializable_to_object(
        NAME,
        &ERROR_INTERNAL,
        CRITERION_CLASS,
        &AccuracyCriterion {
            criterion_id: nonempty_id(
                NAME,
                "criterion id",
                scalar_string(&args[0], NAME, &ERROR_INPUT)?,
            )?,
            target: from_typed_value(NAME, TARGET_CLASS, &args[1])?,
            contribution: policy::contribution(NAME, &args[2])?,
            tolerance: from_typed_value(NAME, TOLERANCE_CLASS, &args[3])?,
            evidence: policy::evidence(NAME, &args[4])?,
            mandatory: logical_from_value(NAME, &args[5])?,
        },
    )
}

#[runtime_builtin(
    name = "fea.AccuracyPlan.new",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn plan(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.into_iter().collect();
    const NAME: &str = "fea.AccuracyPlan.new";
    if args.len() != 6 {
        return Err(builtin_error(
            NAME,
            &ERROR_INPUT,
            "expected id, criteria, unavailableEvidence, exceededLimit, equivalence, and resources",
        ));
    }
    serializable_to_object(
        NAME,
        &ERROR_INTERNAL,
        PLAN_CLASS,
        &AccuracyPlan {
            accuracy_plan_id: AccuracyPlanId(nonempty_id(
                NAME,
                "accuracy plan id",
                scalar_string(&args[0], NAME, &ERROR_INPUT)?,
            )?),
            criteria: object_or_cell(NAME, &args[1], CRITERION_CLASS)?,
            unavailable_evidence: policy::unavailable(NAME, &args[2])?,
            exceeded_limit: policy::limit_action(NAME, &args[3])?,
            equivalence: from_typed_value(NAME, EQUIVALENCE_CLASS, &args[4])?,
            resources: object_payload(NAME, &args[5], RESOURCES_CLASS)?,
        },
    )
}
#[runtime_builtin(
    name = "fea.AccuracyPlan.baseline",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::accuracy"
)]
pub async fn baseline_plan(id: String) -> BuiltinResult<Value> {
    const NAME: &str = "fea.AccuracyPlan.baseline";
    serializable_to_object(
        NAME,
        &ERROR_INTERNAL,
        PLAN_CLASS,
        &AccuracyPlan::baseline(nonempty_id(NAME, "accuracy plan id", id)?),
    )
}

pub(super) fn accuracy_plan(name: &'static str, value: &Value) -> BuiltinResult<AccuracyPlan> {
    object_payload(name, value, PLAN_CLASS)
}

const ACCURACY_STUDY_CLASSES: [ImmutableStudyClass; 6] = [
    ImmutableStudyClass {
        class_name: TARGET_CLASS,
        type_identity: "runmat.fea.accuracy-target",
        fields: VALUE_FIELD,
        methods: &[
            ("observation", "fea.AccuracyTarget.observation"),
            ("quantity", "fea.AccuracyTarget.quantity"),
            ("numericalResult", "fea.AccuracyTarget.numericalResult"),
            ("globalEquilibrium", "fea.AccuracyTarget.globalEquilibrium"),
            ("interfaceClosure", "fea.AccuracyTarget.interfaceClosure"),
            (
                "executionEquivalence",
                "fea.AccuracyTarget.executionEquivalence",
            ),
        ],
    },
    ImmutableStudyClass {
        class_name: TOLERANCE_CLASS,
        type_identity: "runmat.fea.accuracy-tolerance",
        fields: VALUE_FIELD,
        methods: &[
            ("relative", "fea.AccuracyTolerance.relative"),
            ("absolute", "fea.AccuracyTolerance.absolute"),
        ],
    },
    ImmutableStudyClass {
        class_name: EQUIVALENCE_CLASS,
        type_identity: "runmat.fea.numerical-equivalence-policy",
        fields: VALUE_FIELD,
        methods: &[
            (
                "deterministic",
                "fea.NumericalEquivalencePolicy.deterministic",
            ),
            (
                "relativeTolerance",
                "fea.NumericalEquivalencePolicy.relativeTolerance",
            ),
            (
                "absoluteTolerance",
                "fea.NumericalEquivalencePolicy.absoluteTolerance",
            ),
        ],
    },
    ImmutableStudyClass {
        class_name: RESOURCES_CLASS,
        type_identity: "runmat.fea.accuracy-resource-ceiling",
        fields: RESOURCES_FIELDS,
        methods: &[("new", "fea.AccuracyResourceCeiling.new")],
    },
    ImmutableStudyClass {
        class_name: CRITERION_CLASS,
        type_identity: "runmat.fea.accuracy-criterion",
        fields: CRITERION_FIELDS,
        methods: &[("new", "fea.AccuracyCriterion.new")],
    },
    ImmutableStudyClass {
        class_name: PLAN_CLASS,
        type_identity: "runmat.fea.accuracy-plan",
        fields: PLAN_FIELDS,
        methods: &[
            ("new", "fea.AccuracyPlan.new"),
            ("baseline", "fea.AccuracyPlan.baseline"),
        ],
    },
];

pub(super) fn ensure_accuracy_classes_registered() {
    static SCHEMAS: Once = Once::new();
    static RUNTIME_CLASSES: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(classes::ACCURACY_TARGET);
    SCHEMAS.call_once(|| {
        static FIELDS: crate::builtins::fea::object_projection::ProjectionFields =
            std::sync::OnceLock::new();
        register_immutable_schemas(&FIELDS, &ACCURACY_STUDY_CLASSES);
    });
    RUNTIME_CLASSES.ensure(|| register_immutable_runtime_classes(&ACCURACY_STUDY_CLASSES));
}

#[cfg(test)]
mod tests;
