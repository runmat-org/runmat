use std::collections::HashMap;
use std::sync::Once;

use super::*;
use crate::builtins::fea::object_projection::register_value_class;
use crate::builtins::fea::values::{
    finite_numeric_scalar, finite_numeric_vector, finite_numeric_vector3,
    finite_numeric_vector3_samples,
};
use crate::class_registry::declaration::{immutable_property, static_methods};
use crate::class_registry::RuntimeProperty;
use runmat_analysis_core::{
    Acceleration, AngularAcceleration, AngularVelocity, BodyForceDensity, ElectricCharge,
    ElectricChargeDensity, ElectricCurrentDensity, Force, HeatGenerationDensity, MassFlowRate,
    Moment, Signal, SignalApproximationEvidence, SignalExtrapolation, SignalId,
    SignalInterpolation, SignalKnot, SignalOrdinate, SignalPrecision, SignalProvenance,
    SignalRepresentation, SignalShape, SignalValue, TabulatedSignal, TabulatedSignalDomain,
    Traction, VolumeFlowRate,
};
use runmat_builtins::fea_contract::policy_types::classes;
use runmat_execution::value::{CallableOwner, CallableValue};
use runmat_types::{MemberAccess, MemberName};

// Signal class spellings are owned by the catalog's typed class identities.

pub(super) const DISPLACEMENT_SIGNAL_CLASS: &str = classes::DISPLACEMENT_SIGNAL.display_name();
pub(super) const ROTATION_SIGNAL_CLASS: &str = classes::ROTATION_SIGNAL.display_name();
pub(super) const VELOCITY_SIGNAL_CLASS: &str = classes::VELOCITY_SIGNAL.display_name();
pub(super) const ACCELERATION_SIGNAL_CLASS: &str = classes::ACCELERATION_SIGNAL.display_name();
pub(super) const ANGULAR_VELOCITY_SIGNAL_CLASS: &str =
    classes::ANGULAR_VELOCITY_SIGNAL.display_name();
pub(super) const ANGULAR_ACCELERATION_SIGNAL_CLASS: &str =
    classes::ANGULAR_ACCELERATION_SIGNAL.display_name();
pub(super) const FORCE_SIGNAL_CLASS: &str = classes::FORCE_SIGNAL.display_name();
pub(super) const MOMENT_SIGNAL_CLASS: &str = classes::MOMENT_SIGNAL.display_name();
pub(super) const TRACTION_SIGNAL_CLASS: &str = classes::TRACTION_SIGNAL.display_name();
pub(super) const PRESSURE_SIGNAL_CLASS: &str = classes::PRESSURE_SIGNAL.display_name();
pub(super) const BODY_FORCE_SIGNAL_CLASS: &str = classes::BODY_FORCE_SIGNAL.display_name();
pub(super) const TEMPERATURE_SIGNAL_CLASS: &str = classes::TEMPERATURE_SIGNAL.display_name();
pub(super) const TEMPERATURE_DIFFERENCE_SIGNAL_CLASS: &str =
    classes::TEMPERATURE_DIFFERENCE_SIGNAL.display_name();
pub(super) const HEAT_FLUX_SIGNAL_CLASS: &str = classes::HEAT_FLUX_SIGNAL.display_name();
pub(super) const HEAT_GENERATION_SIGNAL_CLASS: &str =
    classes::HEAT_GENERATION_SIGNAL.display_name();
pub(super) const ELECTRIC_POTENTIAL_SIGNAL_CLASS: &str =
    classes::ELECTRIC_POTENTIAL_SIGNAL.display_name();
pub(super) const ELECTRIC_CURRENT_SIGNAL_CLASS: &str =
    classes::ELECTRIC_CURRENT_SIGNAL.display_name();
pub(super) const ELECTRIC_CHARGE_SIGNAL_CLASS: &str =
    classes::ELECTRIC_CHARGE_SIGNAL.display_name();
pub(super) const CURRENT_DENSITY_SIGNAL_CLASS: &str =
    classes::CURRENT_DENSITY_SIGNAL.display_name();
pub(super) const CHARGE_DENSITY_SIGNAL_CLASS: &str = classes::CHARGE_DENSITY_SIGNAL.display_name();
pub(super) const MAGNETIC_VECTOR_POTENTIAL_SIGNAL_CLASS: &str =
    classes::MAGNETIC_VECTOR_POTENTIAL_SIGNAL.display_name();
pub(super) const MASS_FLOW_SIGNAL_CLASS: &str = classes::MASS_FLOW_SIGNAL.display_name();
pub(super) const VOLUME_FLOW_SIGNAL_CLASS: &str = classes::VOLUME_FLOW_SIGNAL.display_name();

const SIGNAL_FIELDS: &[&str] = &["signal", FROZEN_GENERATOR_PROPERTY];
const SIGNAL_REQUIRED_FIELDS: &[&str] = &["signal"];
pub(super) const FROZEN_GENERATOR_PROPERTY: &str = "frozen_generator";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SignalObject {
    signal: PhysicalSignal,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct FrozenSignalGenerator {
    pub(super) signal_id: SignalId,
    pub(super) callable: CallableValue,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct RuntimeSignal {
    pub(super) signal: PhysicalSignal,
    pub(super) frozen_generator: Option<FrozenSignalGenerator>,
}

fn signal_text(builtin: &'static str, value: &Value) -> BuiltinResult<String> {
    if matches!(value, Value::CharArray(chars) if !chars.is_text_row()) {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "expected a character row",
        ));
    }
    scalar_string(value, builtin, &ERROR_INPUT)
}

fn signal_identifier(builtin: &'static str, value: &Value) -> BuiltinResult<String> {
    let id = signal_text(builtin, value)?;
    if !runmat_builtins::fea_contract::catalog_entry::valid_reference_id(&id) {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "signal id must not be empty",
        ));
    }
    Ok(id)
}

fn signal_object(
    builtin: &'static str,
    class_name: &'static str,
    signal: PhysicalSignal,
) -> BuiltinResult<Value> {
    serializable_to_object(
        builtin,
        &ERROR_INTERNAL,
        class_name,
        &SignalObject { signal },
    )
}

fn callable_signal_object(
    builtin: &'static str,
    class_name: &'static str,
    signal: PhysicalSignal,
    callable: CallableValue,
) -> BuiltinResult<Value> {
    let signal_id = signal.signal_id().clone();
    let mut value = signal_object(builtin, class_name, signal)?;
    let Value::Object(object) = &mut value else {
        unreachable!("signal_object always returns an object")
    };
    crate::builtins::fea::object_api::replace(
        builtin,
        object,
        FROZEN_GENERATOR_PROPERTY,
        callable_to_value(builtin, callable)?,
    )?;
    runtime_signal_from_value(builtin, &value).and_then(|runtime| {
        if runtime
            .frozen_generator
            .as_ref()
            .is_some_and(|binding| binding.signal_id == signal_id)
        {
            Ok(value)
        } else {
            Err(builtin_error(
                builtin,
                &ERROR_INTERNAL,
                "frozen signal generator was not retained",
            ))
        }
    })
}

fn callable_to_value(builtin: &'static str, callable: CallableValue) -> BuiltinResult<Value> {
    crate::execution::value_codec::decode_inline_value(
        &runmat_execution::value::ValuePayload::Inline(Box::new(
            runmat_execution::value::InlineValue::Callable(callable),
        )),
    )
    .map_err(|error| builtin_error(builtin, &ERROR_INPUT, error.to_string()))
}

fn constant_signal<Q>(
    id: String,
    shape: SignalShape,
    value: SignalValue<Q>,
    wrap: impl FnOnce(Signal<Q>) -> PhysicalSignal,
) -> PhysicalSignal {
    let frame = matches!(shape, SignalShape::Vector3).then_some(CoordinateFrame::Global);
    wrap(Signal {
        signal_id: SignalId(id),
        shape,
        frame,
        representation: SignalRepresentation::Constant(value),
        precision: SignalPrecision::Real64,
        evidence: SignalApproximationEvidence {
            max_absolute_error: None,
            max_relative_error: None,
            derivative_max_absolute_error: None,
            sample_count: 1,
        },
        provenance: SignalProvenance::Authored,
    })
}

fn constant_form(name: &'static str) -> BuiltinResult<(&'static str, SignalShape)> {
    use runmat_builtins::fea_contract::policy_types::inference::PolicyArg;
    let call = policy_call(name, 2)?;
    let missing = || builtin_error(name, &ERROR_INTERNAL, "invalid constant signal declaration");
    let shape = match call.arguments {
        [PolicyArg::Identifier, PolicyArg::RealScalar] => SignalShape::Scalar,
        [PolicyArg::Identifier, PolicyArg::RealVector3] => SignalShape::Vector3,
        _ => return Err(missing()),
    };
    Ok((call.result.display_name(), shape))
}

macro_rules! constant_binding {
    ($function:ident, $builtin:literal, $quantity:ty, $variant:path $(,)?) => {
        #[runtime_builtin(name = $builtin, binding_variant = "default", builtin_path = "crate::builtins::fea::signals")]
        pub async fn $function(id: Value, value: Value) -> BuiltinResult<Value> {
            let (class, shape) = constant_form($builtin)?;
            let id=signal_identifier($builtin,&id)?;
            let ordinate = match shape {
                SignalShape::Scalar => SignalValue::Scalar(<$quantity>::new(finite_numeric_scalar($builtin, &value, "value")?)),
                SignalShape::Vector3 => SignalValue::Vector3(finite_numeric_vector3($builtin, &value, "components")?.map(<$quantity>::new)),
                _ => return Err(builtin_error($builtin, &ERROR_INTERNAL, "unsupported constant signal shape")),
            };
            signal_object($builtin,class,constant_signal(id,shape,ordinate,$variant))
        }
    };
}

constant_binding!(
    displacement_constant,
    "fea.DisplacementSignal.constantMeters",
    Displacement,
    PhysicalSignal::Displacement,
);
constant_binding!(
    rotation_constant,
    "fea.RotationSignal.constantRadians",
    Rotation,
    PhysicalSignal::Rotation,
);
constant_binding!(
    velocity_constant,
    "fea.VelocitySignal.constantMetersPerSecond",
    Velocity,
    PhysicalSignal::Velocity,
);
constant_binding!(
    acceleration_constant,
    "fea.AccelerationSignal.constantMetersPerSecondSquared",
    Acceleration,
    PhysicalSignal::Acceleration,
);
constant_binding!(
    angular_velocity_constant,
    "fea.AngularVelocitySignal.constantRadiansPerSecond",
    AngularVelocity,
    PhysicalSignal::AngularVelocity,
);
constant_binding!(
    angular_acceleration_constant,
    "fea.AngularAccelerationSignal.constantRadiansPerSecondSquared",
    AngularAcceleration,
    PhysicalSignal::AngularAcceleration,
);
constant_binding!(
    force_constant,
    "fea.ForceSignal.constantNewtons",
    Force,
    PhysicalSignal::Force,
);
constant_binding!(
    moment_constant,
    "fea.MomentSignal.constantNewtonMeters",
    Moment,
    PhysicalSignal::Moment,
);
constant_binding!(
    traction_constant,
    "fea.TractionSignal.constantPascals",
    Traction,
    PhysicalSignal::Traction,
);
constant_binding!(
    pressure_constant,
    "fea.PressureSignal.constantPascals",
    Pressure,
    PhysicalSignal::Pressure,
);
constant_binding!(
    body_force_constant,
    "fea.BodyForceSignal.constantNewtonsPerCubicMeter",
    BodyForceDensity,
    PhysicalSignal::BodyForceDensity,
);
constant_binding!(
    temperature_constant,
    "fea.TemperatureSignal.constantKelvin",
    Temperature,
    PhysicalSignal::Temperature,
);
constant_binding!(
    temperature_difference_constant,
    "fea.TemperatureDifferenceSignal.constantKelvin",
    TemperatureDifference,
    PhysicalSignal::TemperatureDifference,
);
constant_binding!(
    heat_flux_constant,
    "fea.HeatFluxSignal.constantWattsPerSquareMeter",
    HeatFlux,
    PhysicalSignal::HeatFlux,
);
constant_binding!(
    heat_generation_constant,
    "fea.HeatGenerationSignal.constantWattsPerCubicMeter",
    HeatGenerationDensity,
    PhysicalSignal::HeatGenerationDensity,
);
constant_binding!(
    electric_potential_constant,
    "fea.ElectricPotentialSignal.constantVolts",
    ElectricPotential,
    PhysicalSignal::ElectricPotential,
);
constant_binding!(
    electric_current_constant,
    "fea.ElectricCurrentSignal.constantAmperes",
    ElectricCurrent,
    PhysicalSignal::ElectricCurrent,
);
constant_binding!(
    electric_charge_constant,
    "fea.ElectricChargeSignal.constantCoulombs",
    ElectricCharge,
    PhysicalSignal::ElectricCharge,
);
constant_binding!(
    current_density_constant,
    "fea.CurrentDensitySignal.constantAmperesPerSquareMeter",
    ElectricCurrentDensity,
    PhysicalSignal::ElectricCurrentDensity,
);
constant_binding!(
    charge_density_constant,
    "fea.ChargeDensitySignal.constantCoulombsPerCubicMeter",
    ElectricChargeDensity,
    PhysicalSignal::ElectricChargeDensity,
);
constant_binding!(
    magnetic_vector_potential_constant,
    "fea.MagneticVectorPotentialSignal.constantWebersPerMeter",
    MagneticVectorPotential,
    PhysicalSignal::MagneticVectorPotential,
);
constant_binding!(
    mass_flow_constant,
    "fea.MassFlowSignal.constantKilogramsPerSecond",
    MassFlowRate,
    PhysicalSignal::MassFlowRate,
);
constant_binding!(
    volume_flow_constant,
    "fea.VolumeFlowSignal.constantCubicMetersPerSecond",
    VolumeFlowRate,
    PhysicalSignal::VolumeFlowRate,
);

pub(super) mod bindings;
pub(crate) mod callable;
pub(crate) mod knots;
pub(super) mod materialize;
pub(crate) mod time_samples;

pub(super) fn physical_signal_from_value(
    builtin: &'static str,
    value: &Value,
) -> BuiltinResult<PhysicalSignal> {
    let Value::Object(object) = value else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "expected a typed FEA signal object",
        ));
    };
    let expected_quantity =
        signal_class_quantity(object.class_name().display_name()).ok_or_else(|| {
            builtin_error(
                builtin,
                &ERROR_INPUT,
                format!("unsupported FEA signal class `{}`", object.class_name()),
            )
        })?;
    let payload: SignalObject = super::object_payload_omitting(
        builtin,
        value,
        signal_class_name(expected_quantity)
            .ok_or_else(|| builtin_error(builtin, &ERROR_INPUT, "unsupported signal quantity"))?,
        &[FROZEN_GENERATOR_PROPERTY],
    )?;
    if payload.signal.quantity() != expected_quantity {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            format!(
                "{} contains the wrong physical quantity",
                object.class_name()
            ),
        ));
    }
    Ok(payload.signal)
}

pub(super) fn runtime_signal_from_value(
    builtin: &'static str,
    value: &Value,
) -> BuiltinResult<RuntimeSignal> {
    let signal = physical_signal_from_value(builtin, value)?;
    let Value::Object(object) = value else {
        unreachable!("physical_signal_from_value accepted only an object")
    };
    let frozen_generator = object
        .properties()
        .get(FROZEN_GENERATOR_PROPERTY)
        .map(|callable| frozen_generator_from_value(builtin, &signal, callable))
        .transpose()?;
    if signal.generator().is_some() != frozen_generator.is_some() {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "a runtime callable signal must retain exactly one frozen generator binding",
        ));
    }
    Ok(RuntimeSignal {
        signal,
        frozen_generator,
    })
}

fn frozen_generator_from_value(
    builtin: &'static str,
    signal: &PhysicalSignal,
    value: &Value,
) -> BuiltinResult<FrozenSignalGenerator> {
    let payload = crate::execution::value_codec::encode_inline_value(value)
        .map_err(|error| builtin_error(builtin, &ERROR_INPUT, error.to_string()))?;
    let runmat_execution::value::ValuePayload::Inline(value) = payload else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "frozen signal callable must be an inline portable value",
        ));
    };
    let runmat_execution::value::InlineValue::Callable(callable) = *value else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "frozen signal generator must be a function handle or closure",
        ));
    };
    callable
        .validate_identity()
        .map_err(|error| builtin_error(builtin, &ERROR_INPUT, error.to_string()))?;
    if !matches!(callable.owner, CallableOwner::Bound(_)) {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "signal generators must be semantically bound functions or closures",
        ));
    }
    let generator = signal.generator().ok_or_else(|| {
        builtin_error(
            builtin,
            &ERROR_INPUT,
            "only callable-backed signals may retain a frozen generator",
        )
    })?;
    if generator.invocation.callable.display_name() != callable.qualified_name {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "frozen callable identity does not match the signal generator",
        ));
    }
    Ok(FrozenSignalGenerator {
        signal_id: signal.signal_id().clone(),
        callable,
    })
}

fn signal_class_name(quantity: runmat_analysis_core::PhysicalQuantityKind) -> Option<&'static str> {
    use runmat_analysis_core::PhysicalQuantityKind::*;
    Some(match quantity {
        Displacement => DISPLACEMENT_SIGNAL_CLASS,
        Rotation => ROTATION_SIGNAL_CLASS,
        Velocity => VELOCITY_SIGNAL_CLASS,
        Acceleration => ACCELERATION_SIGNAL_CLASS,
        AngularVelocity => ANGULAR_VELOCITY_SIGNAL_CLASS,
        AngularAcceleration => ANGULAR_ACCELERATION_SIGNAL_CLASS,
        Force => FORCE_SIGNAL_CLASS,
        Moment => MOMENT_SIGNAL_CLASS,
        Traction => TRACTION_SIGNAL_CLASS,
        Pressure => PRESSURE_SIGNAL_CLASS,
        BodyForceDensity => BODY_FORCE_SIGNAL_CLASS,
        Temperature => TEMPERATURE_SIGNAL_CLASS,
        TemperatureDifference => TEMPERATURE_DIFFERENCE_SIGNAL_CLASS,
        HeatFlux => HEAT_FLUX_SIGNAL_CLASS,
        HeatGenerationDensity => HEAT_GENERATION_SIGNAL_CLASS,
        ElectricPotential => ELECTRIC_POTENTIAL_SIGNAL_CLASS,
        ElectricCurrent => ELECTRIC_CURRENT_SIGNAL_CLASS,
        ElectricCharge => ELECTRIC_CHARGE_SIGNAL_CLASS,
        ElectricCurrentDensity => CURRENT_DENSITY_SIGNAL_CLASS,
        ElectricChargeDensity => CHARGE_DENSITY_SIGNAL_CLASS,
        MagneticVectorPotential => MAGNETIC_VECTOR_POTENTIAL_SIGNAL_CLASS,
        MassFlowRate => MASS_FLOW_SIGNAL_CLASS,
        VolumeFlowRate => VOLUME_FLOW_SIGNAL_CLASS,
        _ => return None,
    })
}

fn signal_class_quantity(class_name: &str) -> Option<runmat_analysis_core::PhysicalQuantityKind> {
    use runmat_analysis_core::PhysicalQuantityKind::*;
    Some(match class_name {
        DISPLACEMENT_SIGNAL_CLASS => Displacement,
        ROTATION_SIGNAL_CLASS => Rotation,
        VELOCITY_SIGNAL_CLASS => Velocity,
        ACCELERATION_SIGNAL_CLASS => Acceleration,
        ANGULAR_VELOCITY_SIGNAL_CLASS => AngularVelocity,
        ANGULAR_ACCELERATION_SIGNAL_CLASS => AngularAcceleration,
        FORCE_SIGNAL_CLASS => Force,
        MOMENT_SIGNAL_CLASS => Moment,
        TRACTION_SIGNAL_CLASS => Traction,
        PRESSURE_SIGNAL_CLASS => Pressure,
        BODY_FORCE_SIGNAL_CLASS => BodyForceDensity,
        TEMPERATURE_SIGNAL_CLASS => Temperature,
        TEMPERATURE_DIFFERENCE_SIGNAL_CLASS => TemperatureDifference,
        HEAT_FLUX_SIGNAL_CLASS => HeatFlux,
        HEAT_GENERATION_SIGNAL_CLASS => HeatGenerationDensity,
        ELECTRIC_POTENTIAL_SIGNAL_CLASS => ElectricPotential,
        ELECTRIC_CURRENT_SIGNAL_CLASS => ElectricCurrent,
        ELECTRIC_CHARGE_SIGNAL_CLASS => ElectricCharge,
        CURRENT_DENSITY_SIGNAL_CLASS => ElectricCurrentDensity,
        CHARGE_DENSITY_SIGNAL_CLASS => ElectricChargeDensity,
        MAGNETIC_VECTOR_POTENTIAL_SIGNAL_CLASS => MagneticVectorPotential,
        MASS_FLOW_SIGNAL_CLASS => MassFlowRate,
        VOLUME_FLOW_SIGNAL_CLASS => VolumeFlowRate,
        _ => return None,
    })
}

pub(super) fn ensure_signal_classes_registered() {
    knots::ensure_signal_knot_class_registered();
    static PORTABLE_SCHEMAS: Once = Once::new();
    static RUNTIME_CLASSES: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(runmat_types::StaticClassIdentity::new(
            DISPLACEMENT_SIGNAL_CLASS,
        ));
    PORTABLE_SCHEMAS.call_once(|| {
        static PROJECTION_FIELDS: crate::builtins::fea::object_projection::ProjectionFields =
            std::sync::OnceLock::new();
        let mut schemas = Vec::new();
        for (class_name, type_identity, _, _) in signal_schemas() {
            schemas.push(crate::execution::value_codec::ImmutableValueClassSchema {
                class_name,
                type_identity,
                schema_version: 1,
                allowed_fields: SIGNAL_FIELDS,
                required_fields: SIGNAL_REQUIRED_FIELDS,
                validate: validate_signal_object,
            });
        }

        crate::builtins::fea::object_projection::register_schemas(&PROJECTION_FIELDS, schemas);
    });
    RUNTIME_CLASSES.ensure(|| {
        for (class_name, _, method_name, builtin_name) in signal_schemas() {
            register_value_class(
                class_name,
                signal_properties(),
                static_methods([
                    (method_name, builtin_name),
                    ("fromTimeSamples", time_sample_builtin(class_name)),
                    ("fromTimeKnots", time_knot_builtin(class_name)),
                    ("fromFunction", callable::callable_builtin(class_name)),
                ]),
            );
        }
    });
}

fn time_knot_builtin(class_name: &str) -> &'static str {
    match class_name {
        DISPLACEMENT_SIGNAL_CLASS => "fea.DisplacementSignal.fromTimeKnots",
        ROTATION_SIGNAL_CLASS => "fea.RotationSignal.fromTimeKnots",
        VELOCITY_SIGNAL_CLASS => "fea.VelocitySignal.fromTimeKnots",
        ACCELERATION_SIGNAL_CLASS => "fea.AccelerationSignal.fromTimeKnots",
        ANGULAR_VELOCITY_SIGNAL_CLASS => "fea.AngularVelocitySignal.fromTimeKnots",
        ANGULAR_ACCELERATION_SIGNAL_CLASS => "fea.AngularAccelerationSignal.fromTimeKnots",
        FORCE_SIGNAL_CLASS => "fea.ForceSignal.fromTimeKnots",
        MOMENT_SIGNAL_CLASS => "fea.MomentSignal.fromTimeKnots",
        TRACTION_SIGNAL_CLASS => "fea.TractionSignal.fromTimeKnots",
        PRESSURE_SIGNAL_CLASS => "fea.PressureSignal.fromTimeKnots",
        BODY_FORCE_SIGNAL_CLASS => "fea.BodyForceSignal.fromTimeKnots",
        TEMPERATURE_SIGNAL_CLASS => "fea.TemperatureSignal.fromTimeKnots",
        TEMPERATURE_DIFFERENCE_SIGNAL_CLASS => "fea.TemperatureDifferenceSignal.fromTimeKnots",
        HEAT_FLUX_SIGNAL_CLASS => "fea.HeatFluxSignal.fromTimeKnots",
        HEAT_GENERATION_SIGNAL_CLASS => "fea.HeatGenerationSignal.fromTimeKnots",
        ELECTRIC_POTENTIAL_SIGNAL_CLASS => "fea.ElectricPotentialSignal.fromTimeKnots",
        ELECTRIC_CURRENT_SIGNAL_CLASS => "fea.ElectricCurrentSignal.fromTimeKnots",
        ELECTRIC_CHARGE_SIGNAL_CLASS => "fea.ElectricChargeSignal.fromTimeKnots",
        CURRENT_DENSITY_SIGNAL_CLASS => "fea.CurrentDensitySignal.fromTimeKnots",
        CHARGE_DENSITY_SIGNAL_CLASS => "fea.ChargeDensitySignal.fromTimeKnots",
        MAGNETIC_VECTOR_POTENTIAL_SIGNAL_CLASS => "fea.MagneticVectorPotentialSignal.fromTimeKnots",
        MASS_FLOW_SIGNAL_CLASS => "fea.MassFlowSignal.fromTimeKnots",
        VOLUME_FLOW_SIGNAL_CLASS => "fea.VolumeFlowSignal.fromTimeKnots",
        _ => unreachable!("signal schemas contain only known classes"),
    }
}

fn time_sample_builtin(class_name: &str) -> &'static str {
    match class_name {
        DISPLACEMENT_SIGNAL_CLASS => "fea.DisplacementSignal.fromTimeSamples",
        ROTATION_SIGNAL_CLASS => "fea.RotationSignal.fromTimeSamples",
        VELOCITY_SIGNAL_CLASS => "fea.VelocitySignal.fromTimeSamples",
        ACCELERATION_SIGNAL_CLASS => "fea.AccelerationSignal.fromTimeSamples",
        ANGULAR_VELOCITY_SIGNAL_CLASS => "fea.AngularVelocitySignal.fromTimeSamples",
        ANGULAR_ACCELERATION_SIGNAL_CLASS => "fea.AngularAccelerationSignal.fromTimeSamples",
        FORCE_SIGNAL_CLASS => "fea.ForceSignal.fromTimeSamples",
        MOMENT_SIGNAL_CLASS => "fea.MomentSignal.fromTimeSamples",
        TRACTION_SIGNAL_CLASS => "fea.TractionSignal.fromTimeSamples",
        PRESSURE_SIGNAL_CLASS => "fea.PressureSignal.fromTimeSamples",
        BODY_FORCE_SIGNAL_CLASS => "fea.BodyForceSignal.fromTimeSamples",
        TEMPERATURE_SIGNAL_CLASS => "fea.TemperatureSignal.fromTimeSamples",
        TEMPERATURE_DIFFERENCE_SIGNAL_CLASS => "fea.TemperatureDifferenceSignal.fromTimeSamples",
        HEAT_FLUX_SIGNAL_CLASS => "fea.HeatFluxSignal.fromTimeSamples",
        HEAT_GENERATION_SIGNAL_CLASS => "fea.HeatGenerationSignal.fromTimeSamples",
        ELECTRIC_POTENTIAL_SIGNAL_CLASS => "fea.ElectricPotentialSignal.fromTimeSamples",
        ELECTRIC_CURRENT_SIGNAL_CLASS => "fea.ElectricCurrentSignal.fromTimeSamples",
        ELECTRIC_CHARGE_SIGNAL_CLASS => "fea.ElectricChargeSignal.fromTimeSamples",
        CURRENT_DENSITY_SIGNAL_CLASS => "fea.CurrentDensitySignal.fromTimeSamples",
        CHARGE_DENSITY_SIGNAL_CLASS => "fea.ChargeDensitySignal.fromTimeSamples",
        MAGNETIC_VECTOR_POTENTIAL_SIGNAL_CLASS => {
            "fea.MagneticVectorPotentialSignal.fromTimeSamples"
        }
        MASS_FLOW_SIGNAL_CLASS => "fea.MassFlowSignal.fromTimeSamples",
        VOLUME_FLOW_SIGNAL_CLASS => "fea.VolumeFlowSignal.fromTimeSamples",
        _ => unreachable!("signal schemas contain only known classes"),
    }
}

fn validate_signal_object(object: &ObjectInstance) -> Result<(), String> {
    crate::builtins::fea::object_projection::validate(object)?;
    if !matches!(object.properties().get("signal"), Some(Value::Struct(_))) {
        return Err(format!(
            "{}.signal must be a typed structure",
            object.class_name()
        ));
    }
    if let Some(callable) = object.properties().get(FROZEN_GENERATOR_PROPERTY) {
        let payload = crate::execution::value_codec::encode_inline_value(callable)
            .map_err(|error| error.to_string())?;
        if !matches!(
            payload,
            runmat_execution::value::ValuePayload::Inline(value)
                if matches!(*value, runmat_execution::value::InlineValue::Callable(_))
        ) {
            return Err(format!(
                "{}.{} must be a portable callable",
                object.class_name(),
                FROZEN_GENERATOR_PROPERTY
            ));
        }
    }
    Ok(())
}

fn signal_properties() -> HashMap<MemberName, RuntimeProperty> {
    SIGNAL_FIELDS
        .iter()
        .map(|field| {
            let get_access = if *field == FROZEN_GENERATOR_PROPERTY {
                MemberAccess::Private
            } else {
                MemberAccess::Public
            };
            immutable_property(field, get_access)
        })
        .collect()
}

type SignalSchema = (&'static str, &'static str, &'static str, &'static str);

fn signal_schemas() -> [SignalSchema; 23] {
    [
        (
            DISPLACEMENT_SIGNAL_CLASS,
            "runmat.fea.signal.displacement",
            "constantMeters",
            "fea.DisplacementSignal.constantMeters",
        ),
        (
            ROTATION_SIGNAL_CLASS,
            "runmat.fea.signal.rotation",
            "constantRadians",
            "fea.RotationSignal.constantRadians",
        ),
        (
            VELOCITY_SIGNAL_CLASS,
            "runmat.fea.signal.velocity",
            "constantMetersPerSecond",
            "fea.VelocitySignal.constantMetersPerSecond",
        ),
        (
            ACCELERATION_SIGNAL_CLASS,
            "runmat.fea.signal.acceleration",
            "constantMetersPerSecondSquared",
            "fea.AccelerationSignal.constantMetersPerSecondSquared",
        ),
        (
            ANGULAR_VELOCITY_SIGNAL_CLASS,
            "runmat.fea.signal.angular-velocity",
            "constantRadiansPerSecond",
            "fea.AngularVelocitySignal.constantRadiansPerSecond",
        ),
        (
            ANGULAR_ACCELERATION_SIGNAL_CLASS,
            "runmat.fea.signal.angular-acceleration",
            "constantRadiansPerSecondSquared",
            "fea.AngularAccelerationSignal.constantRadiansPerSecondSquared",
        ),
        (
            FORCE_SIGNAL_CLASS,
            "runmat.fea.signal.force",
            "constantNewtons",
            "fea.ForceSignal.constantNewtons",
        ),
        (
            MOMENT_SIGNAL_CLASS,
            "runmat.fea.signal.moment",
            "constantNewtonMeters",
            "fea.MomentSignal.constantNewtonMeters",
        ),
        (
            TRACTION_SIGNAL_CLASS,
            "runmat.fea.signal.traction",
            "constantPascals",
            "fea.TractionSignal.constantPascals",
        ),
        (
            PRESSURE_SIGNAL_CLASS,
            "runmat.fea.signal.pressure",
            "constantPascals",
            "fea.PressureSignal.constantPascals",
        ),
        (
            BODY_FORCE_SIGNAL_CLASS,
            "runmat.fea.signal.body-force",
            "constantNewtonsPerCubicMeter",
            "fea.BodyForceSignal.constantNewtonsPerCubicMeter",
        ),
        (
            TEMPERATURE_SIGNAL_CLASS,
            "runmat.fea.signal.temperature",
            "constantKelvin",
            "fea.TemperatureSignal.constantKelvin",
        ),
        (
            TEMPERATURE_DIFFERENCE_SIGNAL_CLASS,
            "runmat.fea.signal.temperature-difference",
            "constantKelvin",
            "fea.TemperatureDifferenceSignal.constantKelvin",
        ),
        (
            HEAT_FLUX_SIGNAL_CLASS,
            "runmat.fea.signal.heat-flux",
            "constantWattsPerSquareMeter",
            "fea.HeatFluxSignal.constantWattsPerSquareMeter",
        ),
        (
            HEAT_GENERATION_SIGNAL_CLASS,
            "runmat.fea.signal.heat-generation",
            "constantWattsPerCubicMeter",
            "fea.HeatGenerationSignal.constantWattsPerCubicMeter",
        ),
        (
            ELECTRIC_POTENTIAL_SIGNAL_CLASS,
            "runmat.fea.signal.electric-potential",
            "constantVolts",
            "fea.ElectricPotentialSignal.constantVolts",
        ),
        (
            ELECTRIC_CURRENT_SIGNAL_CLASS,
            "runmat.fea.signal.electric-current",
            "constantAmperes",
            "fea.ElectricCurrentSignal.constantAmperes",
        ),
        (
            ELECTRIC_CHARGE_SIGNAL_CLASS,
            "runmat.fea.signal.electric-charge",
            "constantCoulombs",
            "fea.ElectricChargeSignal.constantCoulombs",
        ),
        (
            CURRENT_DENSITY_SIGNAL_CLASS,
            "runmat.fea.signal.current-density",
            "constantAmperesPerSquareMeter",
            "fea.CurrentDensitySignal.constantAmperesPerSquareMeter",
        ),
        (
            CHARGE_DENSITY_SIGNAL_CLASS,
            "runmat.fea.signal.charge-density",
            "constantCoulombsPerCubicMeter",
            "fea.ChargeDensitySignal.constantCoulombsPerCubicMeter",
        ),
        (
            MAGNETIC_VECTOR_POTENTIAL_SIGNAL_CLASS,
            "runmat.fea.signal.magnetic-vector-potential",
            "constantWebersPerMeter",
            "fea.MagneticVectorPotentialSignal.constantWebersPerMeter",
        ),
        (
            MASS_FLOW_SIGNAL_CLASS,
            "runmat.fea.signal.mass-flow",
            "constantKilogramsPerSecond",
            "fea.MassFlowSignal.constantKilogramsPerSecond",
        ),
        (
            VOLUME_FLOW_SIGNAL_CLASS,
            "runmat.fea.signal.volume-flow",
            "constantCubicMetersPerSecond",
            "fea.VolumeFlowSignal.constantCubicMetersPerSecond",
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    mod current_density;
    mod volume_flow;
    use crate::builtins::fea::signal_policies::{
        extrapolation_reject, interpolation_linear, point_continuity_right,
    };
    use futures::executor::block_on;
    use runmat_value::CellArray;

    #[test]
    fn force_signal_is_typed_portable_and_rejects_bad_shape() {
        let components = Value::Tensor(Tensor::new_2d(vec![0.0, -1250.0, 0.0], 1, 3).unwrap());
        let value = block_on(force_constant("tip.force".into(), components)).unwrap();
        let signal = physical_signal_from_value("test", &value).unwrap();
        assert_eq!(
            signal.quantity(),
            runmat_analysis_core::PhysicalQuantityKind::Force
        );
        assert!(matches!(signal.shape(), SignalShape::Vector3));
        assert_eq!(
            crate::execution::value_codec::decode_inline_value(
                &crate::execution::value_codec::encode_inline_value(&value).unwrap()
            )
            .unwrap(),
            value
        );
        assert!(block_on(force_constant(
            "bad".into(),
            Value::Tensor(Tensor::new_2d(vec![1.0, 2.0], 1, 2).unwrap())
        ))
        .is_err());
    }

    #[test]
    fn signal_class_cannot_lie_about_its_quantity() {
        let value = block_on(pressure_constant("pressure".into(), Value::Num(3.0))).unwrap();
        let Value::Object(mut object) = value else {
            unreachable!()
        };
        object = crate::builtins::common::test_support::reclassify_object_unbounded(
            &object,
            FORCE_SIGNAL_CLASS,
        );
        assert!(physical_signal_from_value("test", &Value::Object(object)).is_err());
    }

    #[test]
    fn registered_signals_agree_with_inference_in_both_orientations() {
        use crate::value_fact::value_fact;
        use runmat_builtins::fea_contract::policy_choices::inference::SignalShape as SampleShape;
        use runmat_builtins::{
            builtin_catalog_entry_by_name, infer_catalog_call, BuiltinInferenceRule,
        };
        use runmat_types::{
            CallRequest, LiteralContext, OutputSelection, RequestedOutputCount, ValueKindFact,
        };

        use runmat_types::LiteralValue as L;
        ensure_value_classes_registered();
        assert_eq!(signal_schemas().len(), 23);
        let tensor = |dims: Vec<usize>| {
            let data = (0..dims.iter().product::<usize>())
                .map(|k| k as f64)
                .collect();
            Value::Tensor(Tensor::new(data, dims).unwrap())
        };
        for (class, _, _, constant) in signal_schemas() {
            let name = time_sample_builtin(class);
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            let BuiltinInferenceRule::Identity(rule) = entry.contract.inference_rule else {
                panic!("{name}")
            };
            let form = rule.time_samples().unwrap();
            assert_eq!(form.class.display_name(), class);
            let width = match form.shape {
                SampleShape::Scalar => 1,
                SampleShape::Vector3 => 3,
            };
            let check_call = |name: &'static str, args: &[Value], n, accepted| {
                let entry = builtin_catalog_entry_by_name(name).unwrap();
                let request = CallRequest {
                    arguments: args.iter().map(value_fact).collect(),
                    literals: LiteralContext::new(
                        args.iter()
                            .map(|value| match value {
                                Value::String(text) => L::String(text.as_str().unwrap().to_owned()),
                                Value::Num(n) => L::Number(*n),
                                Value::Tensor(t) => {
                                    let values =
                                        crate::builtins::common::tensor::tensor_into_values_f64(
                                            t.clone(),
                                        );
                                    let rows = t.shape()[0];
                                    if rows == 1 {
                                        L::Vector(values.into_iter().map(L::Number).collect())
                                    } else {
                                        L::Matrix(
                                            (0..rows)
                                                .map(|i| {
                                                    values
                                                        .iter()
                                                        .skip(i)
                                                        .step_by(rows)
                                                        .copied()
                                                        .map(L::Number)
                                                        .collect()
                                                })
                                                .collect(),
                                        )
                                    }
                                }
                                _ => L::Unknown,
                            })
                            .collect(),
                    ),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
                };
                let inferred = infer_catalog_call(entry, &request);
                let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
                    name, args, n,
                ));
                assert_eq!(
                    inferred.diagnostics.is_empty(),
                    accepted,
                    "{name} {n} {:?}",
                    inferred.diagnostics
                );
                assert_eq!(
                    actual.is_ok(),
                    accepted,
                    "{name} {n} {:?}",
                    actual.as_ref().err()
                );
                if accepted && n == 1 {
                    let result = actual.unwrap();
                    let value = result.value().iter().next().unwrap();
                    let observed = value_fact(value);
                    let (ValueKindFact::Object(expected), ValueKindFact::Object(got)) =
                        (&inferred.outputs[0].kind, &observed.kind)
                    else {
                        panic!("{name}")
                    };
                    assert_eq!(
                        expected.runtime_class.as_ref().unwrap().display_name(),
                        class
                    );
                    assert_eq!(expected.runtime_class, got.runtime_class);
                    assert!(observed
                        .shape
                        .is_proven_equivalent(&inferred.outputs[0].shape));
                    let signal = physical_signal_from_value("test", value).unwrap();
                    assert!(matches!(
                        (width, signal.shape()),
                        (1, SignalShape::Scalar) | (3, SignalShape::Vector3)
                    ));
                }
            };
            let check_id = |target: &'static str, valid: &[Value]| {
                let mut args = valid.to_vec();
                for id in [
                    Value::Num(7.),
                    Value::Bool(false),
                    Value::String("  ".into()),
                    Value::String("".into()),
                ] {
                    args[0] = id;
                    check_call(target, &args, 1, false);
                }
                args[0] = Value::CharArray(runmat_value::CharArray::new_row("pulse"));
                check_call(target, &args, 1, true);
            };
            let from_knots = time_knot_builtin(class);
            let knot =
                |t| block_on(knots::continuous(Value::Num(t), tensor(vec![1, width]))).unwrap();
            let knot_values = vec![knot(0.), knot(1.)];
            let cells =
                |dims| Value::Cell(CellArray::new_with_shape(knot_values.clone(), dims).unwrap());
            let mut history = vec![
                Value::String("pulse".into()),
                cells(vec![2, 1]),
                block_on(interpolation_linear()).unwrap(),
                block_on(extrapolation_reject()).unwrap(),
            ];
            check_id(from_knots, &history);
            check_call(from_knots, &history, 0, true);
            check_call(from_knots, &history, 1, true);
            check_call(from_knots, &history, 2, false);
            check_call(from_knots, &history[..3], 1, false);
            history[1] = cells(vec![1, 2]);
            check_call(from_knots, &history, 1, true);
            history[1] = cells(vec![1, 1, 2]);
            check_call(from_knots, &history, 1, false);
            history[1] = Value::Cell(CellArray::new(vec![knot(0.)], 1, 1).unwrap());
            check_call(from_knots, &history, 1, false);
            history[1] =
                Value::Cell(CellArray::new(vec![Value::Num(0.), Value::Num(1.)], 1, 2).unwrap());
            check_call(from_knots, &history, 1, false);
            let mut fixed = vec![Value::String("pulse".into()), tensor(vec![1, width])];
            check_id(constant, &fixed);
            let mut invalid = fixed.clone();
            invalid[1] =
                Value::Tensor(Tensor::new(vec![f64::INFINITY; width], vec![1, width]).unwrap());
            check_call(constant, &invalid, 1, false);
            check_call(constant, &fixed, 0, true);
            check_call(constant, &fixed, 1, true);
            check_call(constant, &fixed, 2, false);
            check_call(constant, &fixed[..1], 1, false);
            fixed[1] = tensor(vec![width, 1]);
            check_call(constant, &fixed, 1, true);
            fixed[1] = tensor(vec![1, 2]);
            check_call(constant, &fixed, 1, false);
            fixed[1] = tensor(vec![1, 1, 3]);
            check_call(constant, &fixed, 1, false);
            fixed[1] = Value::Bool(true);
            check_call(constant, &fixed, 1, false);
            let check = |args: &[Value], n, accepted| check_call(name, args, n, accepted);
            let mut args = vec![
                Value::String("pulse".into()),
                tensor(vec![1, 2]),
                tensor(vec![2, width]),
                block_on(interpolation_linear()).unwrap(),
                block_on(extrapolation_reject()).unwrap(),
            ];
            check_id(name, &args);
            for times in [vec![0., 0.], vec![2., 1.], vec![0., f64::NAN]] {
                let mut invalid = args.clone();
                invalid[1] = Value::Tensor(Tensor::new(times, vec![2, 1]).unwrap());
                check(&invalid, 1, false);
                let dynamic = CallRequest {
                    arguments: invalid.iter().map(value_fact).collect(),
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
                };
                assert!(
                    infer_catalog_call(entry, &dynamic).diagnostics.is_empty(),
                    "{name}"
                );
            }
            let mut invalid = args.clone();
            invalid[2] =
                Value::Tensor(Tensor::new(vec![f64::NAN; 2 * width], vec![2, width]).unwrap());
            check(&invalid, 1, false);
            check(&args, 0, true);
            check(&args, 1, true);
            check(&args, 2, false);
            check(&args[..4], 1, false);
            args[1] = tensor(vec![2, 1]);
            args[2] = tensor(vec![width, 2]);
            check(&args, 1, true);
            args.swap(3, 4);
            check(&args, 1, false);
            args.swap(3, 4);
            for dims in [vec![4, width], vec![2, 2], vec![1, width, 2]] {
                args[2] = tensor(dims);
                check(&args, 1, false);
            }
        }
    }

    #[test]
    fn vector_samples_use_rows_for_square_matrices_and_transpose_columns() {
        let samples = |rows, cols| {
            let values = Value::Tensor(
                Tensor::new_2d((0..rows * cols).map(|k| k as f64).collect(), rows, cols).unwrap(),
            );
            finite_numeric_vector3_samples("test", &values, rows * cols / 3, "values").unwrap()
        };
        assert_eq!(samples(3, 2), vec![[0., 1., 2.], [3., 4., 5.]]);
        assert_eq!(samples(2, 3), vec![[0., 2., 4.], [1., 3., 5.]]);
        assert_eq!(
            samples(3, 3),
            vec![[0., 3., 6.], [1., 4., 7.], [2., 5., 8.]]
        );
    }

    #[test]
    fn time_samples_preserve_vector_samples_and_closed_policies() {
        let times = Value::Tensor(Tensor::new_2d(vec![0.0, 0.25], 2, 1).unwrap());
        let values =
            Value::Tensor(Tensor::new_2d(vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0], 2, 3).unwrap());
        let signal = block_on(time_samples::force_time_samples(
            "pulse".into(),
            times,
            values,
            block_on(interpolation_linear()).unwrap(),
            block_on(extrapolation_reject()).unwrap(),
        ))
        .unwrap();
        let PhysicalSignal::Force(signal) = physical_signal_from_value("test", &signal).unwrap()
        else {
            panic!("typed class must contain a force signal")
        };
        assert_eq!(signal.evidence.sample_count, 2);
        let SignalRepresentation::Tabulated(table) = signal.representation else {
            panic!("time samples must create a tabulated signal")
        };
        assert_eq!(table.interpolation, SignalInterpolation::Linear);
        assert_eq!(table.extrapolation, SignalExtrapolation::Reject);
        assert_eq!(
            table
                .knots
                .into_iter()
                .map(|knot| knot.value)
                .collect::<Vec<_>>(),
            vec![
                runmat_analysis_core::SignalKnotValue::Continuous(SignalOrdinate::Real(
                    SignalValue::Vector3([Force::new(0.0), Force::new(1.0), Force::new(2.0),])
                )),
                runmat_analysis_core::SignalKnotValue::Continuous(SignalOrdinate::Real(
                    SignalValue::Vector3([Force::new(10.0), Force::new(11.0), Force::new(12.0),])
                )),
            ]
        );
    }

    #[test]
    fn time_samples_reject_unsorted_axes_and_mismatched_values() {
        let interpolation = block_on(interpolation_linear()).unwrap();
        let extrapolation = block_on(extrapolation_reject()).unwrap();
        let unsorted = Value::Tensor(Tensor::new_2d(vec![0.0, 0.5, 0.25], 3, 1).unwrap());
        let values = Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0], 3, 1).unwrap());
        assert!(block_on(time_samples::pressure_time_samples(
            "bad-axis".into(),
            unsorted,
            values,
            interpolation.clone(),
            extrapolation.clone(),
        ))
        .is_err());

        let times = Value::Tensor(Tensor::new_2d(vec![0.0, 0.5], 2, 1).unwrap());
        let values = Value::Tensor(Tensor::new_2d(vec![1.0], 1, 1).unwrap());
        assert!(block_on(time_samples::pressure_time_samples(
            "bad-values".into(),
            times,
            values,
            interpolation,
            extrapolation,
        ))
        .is_err());
    }

    #[test]
    fn time_knots_author_a_typed_jump_without_losing_its_sides() {
        let scalar = |value| Value::Num(value);
        let first = block_on(knots::continuous(scalar(0.0), scalar(273.0))).unwrap();
        let jump = block_on(knots::jump(
            scalar(0.5),
            scalar(273.0),
            scalar(373.0),
            block_on(point_continuity_right()).unwrap(),
        ))
        .unwrap();
        let last = block_on(knots::continuous(scalar(1.0), scalar(373.0))).unwrap();
        let knots = Value::Cell(CellArray::new(vec![first, jump, last], 3, 1).unwrap());
        let value = block_on(knots::temperature(
            "thermal.step".into(),
            knots,
            block_on(interpolation_linear()).unwrap(),
            block_on(extrapolation_reject()).unwrap(),
        ))
        .unwrap();
        let PhysicalSignal::Temperature(signal) =
            physical_signal_from_value("test", &value).unwrap()
        else {
            panic!("typed class must contain a temperature signal")
        };
        let SignalRepresentation::Tabulated(table) = signal.representation else {
            panic!("time knots must create a tabulated signal")
        };
        assert!(matches!(
            &table.knots[1].value,
            runmat_analysis_core::SignalKnotValue::Jump {
                left_limit: SignalOrdinate::Real(SignalValue::Scalar(left)),
                right_limit: SignalOrdinate::Real(SignalValue::Scalar(right)),
                continuity: runmat_analysis_core::SignalPointContinuity::Right,
            } if left.canonical_value() == 273.0 && right.canonical_value() == 373.0
        ));
    }

    #[test]
    fn time_knots_reject_endpoint_jumps_and_mixed_shapes() {
        let scalar = |value| Value::Num(value);
        let jump = block_on(knots::jump(
            scalar(0.0),
            scalar(0.0),
            scalar(1.0),
            block_on(point_continuity_right()).unwrap(),
        ))
        .unwrap();
        let last = block_on(knots::continuous(scalar(1.0), scalar(1.0))).unwrap();
        let endpoint_jump = Value::Cell(CellArray::new(vec![jump, last], 1, 2).unwrap());
        assert!(block_on(knots::temperature(
            "bad.endpoint".into(),
            endpoint_jump,
            block_on(interpolation_linear()).unwrap(),
            block_on(extrapolation_reject()).unwrap(),
        ))
        .is_err());

        let first = block_on(knots::continuous(scalar(0.0), scalar(0.0))).unwrap();
        let vector = block_on(knots::continuous(
            scalar(1.0),
            Value::Tensor(Tensor::new_2d(vec![1.0, 2.0, 3.0], 1, 3).unwrap()),
        ))
        .unwrap();
        let mixed = Value::Cell(CellArray::new(vec![first, vector], 1, 2).unwrap());
        assert!(block_on(knots::temperature(
            "bad.shape".into(),
            mixed,
            block_on(interpolation_linear()).unwrap(),
            block_on(extrapolation_reject()).unwrap(),
        ))
        .is_err());
    }
}
