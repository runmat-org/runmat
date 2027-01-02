use super::*;
use crate::builtins::fea::object_projection::register_value_class;
use crate::class_registry::declaration::{immutable_properties, static_methods};
use runmat_builtins::fea_contract::policy_choices::inference::SignalShape as SampleShape;

pub(super) const SIGNAL_KNOT_CLASS: &str =
    runmat_builtins::fea_contract::policy_types::classes::SIGNAL_KNOT.display_name();
const SIGNAL_KNOT_FIELDS: &[&str] = &["knot"];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimeSignalKnot {
    abscissa: f64,
    value: RuntimeSignalKnotValue,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SignalKnotObject {
    knot: RuntimeSignalKnot,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum RuntimeSignalKnotValue {
    Continuous(Vec<f64>),
    Jump {
        left_limit: Vec<f64>,
        right_limit: Vec<f64>,
        continuity: runmat_analysis_core::SignalPointContinuity,
    },
}

fn raw_ordinate(builtin: &'static str, value: &Value, label: &str) -> BuiltinResult<Vec<f64>> {
    if matches!(value, Value::Tensor(tensor) if tensor.len() != 1) {
        return finite_numeric_vector3(builtin, value, label).map(Vec::from);
    }
    Ok(vec![finite_numeric_scalar(builtin, value, label)?])
}

fn knot_object(builtin: &'static str, knot: RuntimeSignalKnot) -> BuiltinResult<Value> {
    serializable_to_object(
        builtin,
        &ERROR_INTERNAL,
        SIGNAL_KNOT_CLASS,
        &SignalKnotObject { knot },
    )
}

#[runtime_builtin(
    name = "fea.SignalKnot.continuous",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::signals::knots"
)]
pub async fn continuous(abscissa: Value, value: Value) -> BuiltinResult<Value> {
    super::policy_call("fea.SignalKnot.continuous", 2)?;
    let abscissa = finite_numeric_scalar("fea.SignalKnot.continuous", &abscissa, "abscissa")?;
    let value = raw_ordinate("fea.SignalKnot.continuous", &value, "value")?;
    knot_object(
        "fea.SignalKnot.continuous",
        RuntimeSignalKnot {
            abscissa: canonical_zero(abscissa),
            value: RuntimeSignalKnotValue::Continuous(value),
        },
    )
}

#[runtime_builtin(
    name = "fea.SignalKnot.jump",
    binding_variant = "default",
    builtin_path = "crate::builtins::fea::signals::knots"
)]
pub async fn jump(
    abscissa: Value,
    left_limit: Value,
    right_limit: Value,
    continuity: Value,
) -> BuiltinResult<Value> {
    let builtin = "fea.SignalKnot.jump";
    super::policy_call(builtin, 4)?;
    let abscissa = finite_numeric_scalar(builtin, &abscissa, "abscissa")?;
    let left_limit = raw_ordinate(builtin, &left_limit, "leftLimit")?;
    let right_limit = raw_ordinate(builtin, &right_limit, "rightLimit")?;
    if left_limit.len() != right_limit.len() {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "leftLimit and rightLimit must have the same shape",
        ));
    }
    knot_object(
        builtin,
        RuntimeSignalKnot {
            abscissa: canonical_zero(abscissa),
            value: RuntimeSignalKnotValue::Jump {
                left_limit,
                right_limit,
                continuity: super::super::signal_policies::point_continuity_from_value(
                    builtin,
                    &continuity,
                )?,
            },
        },
    )
}

fn canonical_zero(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn runtime_knots(builtin: &'static str, value: &Value) -> BuiltinResult<Vec<RuntimeSignalKnot>> {
    let Value::Cell(cell) = value else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "knots must be a row or column cell array",
        ));
    };
    if !matches!(cell.shape(),[rows,cols] if SampleShape::Scalar.layout(Some(*rows),Some(*cols),None).is_some())
    {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "knots must contain at least two values in a row or column cell array",
        ));
    }
    let knots = cell
        .data()
        .iter()
        .map(|value| {
            object_payload::<SignalKnotObject>(builtin, value, SIGNAL_KNOT_CLASS).and_then(
                |object| {
                    validate_runtime_knot(&object.knot)
                        .map_err(|message| builtin_error(builtin, &ERROR_INPUT, message))?;
                    Ok(object.knot)
                },
            )
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if knots
        .windows(2)
        .any(|pair| pair[0].abscissa >= pair[1].abscissa)
    {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "knot abscissae must be strictly increasing",
        ));
    }
    if matches!(
        knots.first().map(|knot| &knot.value),
        Some(RuntimeSignalKnotValue::Jump { .. })
    ) || matches!(
        knots.last().map(|knot| &knot.value),
        Some(RuntimeSignalKnotValue::Jump { .. })
    ) {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "jump knots must be interior to the signal domain",
        ));
    }
    let width = knot_width(&knots[0]);
    if knots.iter().any(|knot| knot_width(knot) != width) {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "all knot ordinates must have the same scalar or vector shape",
        ));
    }
    Ok(knots)
}

fn knot_width(knot: &RuntimeSignalKnot) -> usize {
    match &knot.value {
        RuntimeSignalKnotValue::Continuous(value) => value.len(),
        RuntimeSignalKnotValue::Jump { left_limit, .. } => left_limit.len(),
    }
}

fn validate_runtime_knot(knot: &RuntimeSignalKnot) -> Result<(), String> {
    if !knot.abscissa.is_finite() {
        return Err("signal-knot abscissa must be finite".into());
    }
    if knot.abscissa == 0.0 && knot.abscissa.to_bits() != 0.0f64.to_bits() {
        return Err("signal-knot abscissa must encode zero canonically".into());
    }
    let valid_ordinate =
        |value: &[f64]| matches!(value.len(), 1 | 3) && value.iter().all(|entry| entry.is_finite());
    match &knot.value {
        RuntimeSignalKnotValue::Continuous(value) if valid_ordinate(value) => Ok(()),
        RuntimeSignalKnotValue::Jump {
            left_limit,
            right_limit,
            ..
        } if left_limit.len() == right_limit.len()
            && valid_ordinate(left_limit)
            && valid_ordinate(right_limit) =>
        {
            Ok(())
        }
        RuntimeSignalKnotValue::Jump {
            left_limit,
            right_limit,
            ..
        } if left_limit.len() != right_limit.len() => {
            Err("jump-knot limits must have the same shape".into())
        }
        _ => Err("signal-knot ordinates must be finite scalars or three-component vectors".into()),
    }
}

fn validate_signal_knot_object(object: &ObjectInstance) -> Result<(), String> {
    crate::builtins::fea::object_projection::validate(object)?;
    let payload = object_payload::<SignalKnotObject>(
        "fea.SignalKnot portable value",
        &Value::Object(object.clone()),
        SIGNAL_KNOT_CLASS,
    )
    .map_err(|error| error.to_string())?;
    validate_runtime_knot(&payload.knot)
}

fn typed_knots<Q>(
    builtin: &'static str,
    value: &Value,
    shape: SampleShape,
    convert: impl Fn(&[f64]) -> SignalOrdinate<Q>,
) -> BuiltinResult<Vec<SignalKnot<Q>>> {
    let width = shape.components();
    runtime_knots(builtin, value)?
        .into_iter()
        .map(|knot| {
            if knot_width(&knot) != width {
                return Err(builtin_error(
                    builtin,
                    &ERROR_INPUT,
                    if width == 1 {
                        "signal requires scalar knot ordinates"
                    } else {
                        "signal requires three-component knot ordinates"
                    },
                ));
            }
            Ok(SignalKnot {
                abscissa: knot.abscissa,
                value: match knot.value {
                    RuntimeSignalKnotValue::Continuous(value) => {
                        runmat_analysis_core::SignalKnotValue::Continuous(convert(&value))
                    }
                    RuntimeSignalKnotValue::Jump {
                        left_limit,
                        right_limit,
                        continuity,
                    } => runmat_analysis_core::SignalKnotValue::Jump {
                        left_limit: convert(&left_limit),
                        right_limit: convert(&right_limit),
                        continuity,
                    },
                },
            })
        })
        .collect()
}

fn time_knot_signal<Q>(
    id: String,
    shape: SignalShape,
    knots: Vec<SignalKnot<Q>>,
    interpolation: SignalInterpolation,
    extrapolation: SignalExtrapolation,
    wrap: impl FnOnce(Signal<Q>) -> PhysicalSignal,
) -> PhysicalSignal {
    let sample_count = knots.len();
    let frame = matches!(shape, SignalShape::Vector3).then_some(CoordinateFrame::Global);
    wrap(Signal {
        signal_id: SignalId(id),
        shape,
        frame,
        representation: SignalRepresentation::Tabulated(TabulatedSignal {
            domain: TabulatedSignalDomain::TimeSeconds,
            knots,
            interpolation,
            extrapolation,
        }),
        precision: SignalPrecision::Real64,
        evidence: SignalApproximationEvidence {
            max_absolute_error: None,
            max_relative_error: None,
            derivative_max_absolute_error: None,
            sample_count,
        },
        provenance: SignalProvenance::Authored,
    })
}

fn knot_form(name: &'static str) -> BuiltinResult<(&'static str, SampleShape)> {
    use runmat_builtins::fea_contract::policy_types::inference::PolicyArg;
    let call = super::policy_call(name, 4)?;
    let [PolicyArg::Identifier, PolicyArg::SignalKnots(shape), PolicyArg::Typed(_), PolicyArg::Typed(_)] =
        call.arguments
    else {
        return Err(builtin_error(
            name,
            &ERROR_INTERNAL,
            "invalid time knot declaration",
        ));
    };
    Ok((call.result.display_name(), *shape))
}

macro_rules! time_knots_builtin {
    ($function:ident, $builtin:literal, $quantity:ty, $variant:path $(,)?) => {
        #[runtime_builtin(name = $builtin, binding_variant = "default", builtin_path = "crate::builtins::fea::signals::knots")]
        pub async fn $function(id: Value, knots: Value, interpolation: Value, extrapolation: Value) -> BuiltinResult<Value> {
            let (class, shape) = knot_form($builtin)?;
            let id=super::signal_identifier($builtin,&id)?;
            let (shape, knots) = match shape {
                SampleShape::Scalar => (SignalShape::Scalar,typed_knots($builtin, &knots, shape, |value| SignalOrdinate::Real(SignalValue::Scalar(<$quantity>::new(value[0]))))?),
                SampleShape::Vector3 => (SignalShape::Vector3,typed_knots($builtin, &knots, shape, |value| SignalOrdinate::Real(SignalValue::Vector3([<$quantity>::new(value[0]), <$quantity>::new(value[1]), <$quantity>::new(value[2])])))?),
            };
            let (interpolation, extrapolation) = super::time_samples::policies($builtin, &interpolation, &extrapolation)?;
            signal_object($builtin, class, time_knot_signal(id, shape, knots, interpolation, extrapolation, $variant))
        }
    };
}

time_knots_builtin!(
    displacement,
    "fea.DisplacementSignal.fromTimeKnots",
    Displacement,
    PhysicalSignal::Displacement,
);
time_knots_builtin!(
    rotation,
    "fea.RotationSignal.fromTimeKnots",
    Rotation,
    PhysicalSignal::Rotation,
);
time_knots_builtin!(
    velocity,
    "fea.VelocitySignal.fromTimeKnots",
    Velocity,
    PhysicalSignal::Velocity,
);
time_knots_builtin!(
    acceleration,
    "fea.AccelerationSignal.fromTimeKnots",
    Acceleration,
    PhysicalSignal::Acceleration,
);
time_knots_builtin!(
    angular_velocity,
    "fea.AngularVelocitySignal.fromTimeKnots",
    AngularVelocity,
    PhysicalSignal::AngularVelocity,
);
time_knots_builtin!(
    angular_acceleration,
    "fea.AngularAccelerationSignal.fromTimeKnots",
    AngularAcceleration,
    PhysicalSignal::AngularAcceleration,
);
time_knots_builtin!(
    force,
    "fea.ForceSignal.fromTimeKnots",
    Force,
    PhysicalSignal::Force,
);
time_knots_builtin!(
    moment,
    "fea.MomentSignal.fromTimeKnots",
    Moment,
    PhysicalSignal::Moment,
);
time_knots_builtin!(
    traction,
    "fea.TractionSignal.fromTimeKnots",
    Traction,
    PhysicalSignal::Traction,
);
time_knots_builtin!(
    pressure,
    "fea.PressureSignal.fromTimeKnots",
    Pressure,
    PhysicalSignal::Pressure,
);
time_knots_builtin!(
    body_force,
    "fea.BodyForceSignal.fromTimeKnots",
    BodyForceDensity,
    PhysicalSignal::BodyForceDensity,
);
time_knots_builtin!(
    temperature,
    "fea.TemperatureSignal.fromTimeKnots",
    Temperature,
    PhysicalSignal::Temperature,
);
time_knots_builtin!(
    temperature_difference,
    "fea.TemperatureDifferenceSignal.fromTimeKnots",
    TemperatureDifference,
    PhysicalSignal::TemperatureDifference,
);
time_knots_builtin!(
    heat_flux,
    "fea.HeatFluxSignal.fromTimeKnots",
    HeatFlux,
    PhysicalSignal::HeatFlux,
);
time_knots_builtin!(
    heat_generation,
    "fea.HeatGenerationSignal.fromTimeKnots",
    HeatGenerationDensity,
    PhysicalSignal::HeatGenerationDensity,
);
time_knots_builtin!(
    electric_potential,
    "fea.ElectricPotentialSignal.fromTimeKnots",
    ElectricPotential,
    PhysicalSignal::ElectricPotential,
);
time_knots_builtin!(
    electric_current,
    "fea.ElectricCurrentSignal.fromTimeKnots",
    ElectricCurrent,
    PhysicalSignal::ElectricCurrent,
);
time_knots_builtin!(
    electric_charge,
    "fea.ElectricChargeSignal.fromTimeKnots",
    ElectricCharge,
    PhysicalSignal::ElectricCharge,
);
time_knots_builtin!(
    current_density,
    "fea.CurrentDensitySignal.fromTimeKnots",
    ElectricCurrentDensity,
    PhysicalSignal::ElectricCurrentDensity,
);
time_knots_builtin!(
    charge_density,
    "fea.ChargeDensitySignal.fromTimeKnots",
    ElectricChargeDensity,
    PhysicalSignal::ElectricChargeDensity,
);
time_knots_builtin!(
    magnetic_vector_potential,
    "fea.MagneticVectorPotentialSignal.fromTimeKnots",
    MagneticVectorPotential,
    PhysicalSignal::MagneticVectorPotential,
);
time_knots_builtin!(
    mass_flow,
    "fea.MassFlowSignal.fromTimeKnots",
    MassFlowRate,
    PhysicalSignal::MassFlowRate,
);
time_knots_builtin!(
    volume_flow,
    "fea.VolumeFlowSignal.fromTimeKnots",
    VolumeFlowRate,
    PhysicalSignal::VolumeFlowRate,
);

pub(super) fn ensure_signal_knot_class_registered() {
    static PORTABLE_SCHEMA: Once = Once::new();
    static RUNTIME_CLASS: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(runmat_types::StaticClassIdentity::new(
            SIGNAL_KNOT_CLASS,
        ));
    PORTABLE_SCHEMA.call_once(|| {
        static PROJECTION_FIELDS: crate::builtins::fea::object_projection::ProjectionFields =
            std::sync::OnceLock::new();
        let schemas = vec![crate::execution::value_codec::ImmutableValueClassSchema {
            class_name: SIGNAL_KNOT_CLASS,
            type_identity: "runmat.fea.signal-knot",
            schema_version: 1,
            allowed_fields: SIGNAL_KNOT_FIELDS,
            required_fields: SIGNAL_KNOT_FIELDS,
            validate: validate_signal_knot_object,
        }];

        crate::builtins::fea::object_projection::register_schemas(&PROJECTION_FIELDS, schemas);
    });
    RUNTIME_CLASS.ensure(|| {
        register_value_class(
            SIGNAL_KNOT_CLASS,
            immutable_properties(SIGNAL_KNOT_FIELDS),
            static_methods([
                ("continuous", "fea.SignalKnot.continuous"),
                ("jump", "fea.SignalKnot.jump"),
            ]),
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;

    #[test]
    fn registered_knot_calls_compare_scalar_storage_vector_rank_and_limit_width() {
        use crate::value_fact::value_fact;
        use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
        use runmat_types::{CallRequest, LiteralContext, OutputSelection, RequestedOutputCount};
        ensure_value_classes_registered();
        let check = |name: &'static str, args: &[Value], n, accepted| {
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            let request = CallRequest {
                arguments: args.iter().map(value_fact).collect(),
                literals: LiteralContext::default(),
                outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
            };
            let inferred = infer_catalog_call(entry, &request);
            let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
                name, args, n,
            ));
            assert_eq!(
                inferred.diagnostics.is_empty(),
                accepted,
                "{name} {:?}",
                inferred.diagnostics
            );
            assert_eq!(
                actual.is_ok(),
                accepted,
                "{name} {:?}",
                actual.as_ref().err()
            );
            if accepted && n == 1 {
                let result = actual.unwrap();
                let value = result.value().iter().next().unwrap();
                let knot: SignalKnotObject =
                    object_payload("test", value, SIGNAL_KNOT_CLASS).unwrap();
                assert_eq!(
                    knot_width(&knot.knot),
                    if matches!(&args[1],Value::Tensor(t) if t.len()==3) {
                        3
                    } else {
                        1
                    }
                );
            }
        };
        let scalar = Value::Tensor(Tensor::new_2d(vec![1.], 1, 1).unwrap());
        let vector = Value::Tensor(Tensor::new_2d(vec![1., 2., 3.], 1, 3).unwrap());
        let invalid = Value::Tensor(Tensor::new(vec![1., 2., 3.], vec![1, 1, 3]).unwrap());
        let continuity =
            block_on(super::super::super::signal_policies::point_continuity_right()).unwrap();
        for (ordinate, ok) in [
            (Value::Num(1.), true),
            (scalar.clone(), true),
            (vector.clone(), true),
            (invalid, false),
        ] {
            let two = [Value::Num(0.), ordinate.clone()];
            let four = [
                Value::Num(0.),
                ordinate.clone(),
                ordinate,
                continuity.clone(),
            ];
            for n in 0..=2 {
                check("fea.SignalKnot.continuous", &two, n, ok && n <= 1);
                check("fea.SignalKnot.jump", &four, n, ok && n <= 1);
            }
        }
        check(
            "fea.SignalKnot.jump",
            &[Value::Num(0.), scalar, vector, continuity],
            1,
            false,
        );
    }

    #[test]
    fn portable_knots_normalize_authored_zero_and_reject_noncanonical_payloads() {
        ensure_signal_knot_class_registered();
        let value = block_on(continuous(Value::Num(-0.0), Value::Num(1.0))).unwrap();
        let payload: SignalKnotObject = object_payload("test", &value, SIGNAL_KNOT_CLASS).unwrap();
        assert_eq!(payload.knot.abscissa.to_bits(), 0.0f64.to_bits());
        assert!(crate::execution::value_codec::encode_inline_value(&value).is_ok());

        let malformed = knot_object(
            "test",
            RuntimeSignalKnot {
                abscissa: -0.0,
                value: RuntimeSignalKnotValue::Continuous(vec![1.0]),
            },
        )
        .unwrap();
        assert!(crate::execution::value_codec::encode_inline_value(&malformed).is_err());
    }
}
