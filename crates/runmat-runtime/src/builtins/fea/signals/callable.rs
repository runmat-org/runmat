use super::*;
use runmat_analysis_core::{
    GeneratorArgument, GeneratorCallable, GeneratorDomain, GeneratorEffectPolicy, SignalGenerator,
    SignalSamplingPolicy,
};
use runmat_execution::value::{CallableOwner, CallableValue, InlineValue, ValuePayload};

macro_rules! callable_signal_builtin {
    (
        $function:ident, $builtin:literal, $variant:path $(,)?
    ) => {
        #[runtime_builtin(
                                            name = $builtin,
                                            binding_variant = "default",
                                            builtin_path = "crate::builtins::fea::signals::callable"
                                        )]
        pub async fn $function(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
            let args: Vec<Value> = args.into_iter().collect();
            callable_signal($builtin, $variant, args)
        }
    };
}

callable_signal_builtin!(
    displacement,
    "fea.DisplacementSignal.fromFunction",
    PhysicalSignal::Displacement,
);
callable_signal_builtin!(
    rotation,
    "fea.RotationSignal.fromFunction",
    PhysicalSignal::Rotation,
);
callable_signal_builtin!(
    velocity,
    "fea.VelocitySignal.fromFunction",
    PhysicalSignal::Velocity,
);
callable_signal_builtin!(
    acceleration,
    "fea.AccelerationSignal.fromFunction",
    PhysicalSignal::Acceleration,
);
callable_signal_builtin!(
    angular_velocity,
    "fea.AngularVelocitySignal.fromFunction",
    PhysicalSignal::AngularVelocity,
);
callable_signal_builtin!(
    angular_acceleration,
    "fea.AngularAccelerationSignal.fromFunction",
    PhysicalSignal::AngularAcceleration,
);
callable_signal_builtin!(force, "fea.ForceSignal.fromFunction", PhysicalSignal::Force,);
callable_signal_builtin!(
    moment,
    "fea.MomentSignal.fromFunction",
    PhysicalSignal::Moment,
);
callable_signal_builtin!(
    traction,
    "fea.TractionSignal.fromFunction",
    PhysicalSignal::Traction,
);
callable_signal_builtin!(
    pressure,
    "fea.PressureSignal.fromFunction",
    PhysicalSignal::Pressure,
);
callable_signal_builtin!(
    body_force,
    "fea.BodyForceSignal.fromFunction",
    PhysicalSignal::BodyForceDensity,
);
callable_signal_builtin!(
    temperature,
    "fea.TemperatureSignal.fromFunction",
    PhysicalSignal::Temperature,
);
callable_signal_builtin!(
    temperature_difference,
    "fea.TemperatureDifferenceSignal.fromFunction",
    PhysicalSignal::TemperatureDifference,
);
callable_signal_builtin!(
    heat_flux,
    "fea.HeatFluxSignal.fromFunction",
    PhysicalSignal::HeatFlux,
);
callable_signal_builtin!(
    heat_generation,
    "fea.HeatGenerationSignal.fromFunction",
    PhysicalSignal::HeatGenerationDensity,
);
callable_signal_builtin!(
    electric_potential,
    "fea.ElectricPotentialSignal.fromFunction",
    PhysicalSignal::ElectricPotential,
);
callable_signal_builtin!(
    electric_current,
    "fea.ElectricCurrentSignal.fromFunction",
    PhysicalSignal::ElectricCurrent,
);
callable_signal_builtin!(
    electric_charge,
    "fea.ElectricChargeSignal.fromFunction",
    PhysicalSignal::ElectricCharge,
);
callable_signal_builtin!(
    current_density,
    "fea.CurrentDensitySignal.fromFunction",
    PhysicalSignal::ElectricCurrentDensity,
);
callable_signal_builtin!(
    charge_density,
    "fea.ChargeDensitySignal.fromFunction",
    PhysicalSignal::ElectricChargeDensity,
);
callable_signal_builtin!(
    magnetic_vector_potential,
    "fea.MagneticVectorPotentialSignal.fromFunction",
    PhysicalSignal::MagneticVectorPotential,
);
callable_signal_builtin!(
    mass_flow,
    "fea.MassFlowSignal.fromFunction",
    PhysicalSignal::MassFlowRate,
);
callable_signal_builtin!(
    volume_flow,
    "fea.VolumeFlowSignal.fromFunction",
    PhysicalSignal::VolumeFlowRate,
);

fn callable_signal<Q>(
    builtin: &'static str,
    wrap: impl FnOnce(Signal<Q>) -> PhysicalSignal,
    args: Vec<Value>,
) -> BuiltinResult<Value> {
    use runmat_builtins::fea_contract::policy_choices::{
        descriptor::{FunctionSignalOption, FunctionSignalOptions},
        inference::SignalShape as SampleShape,
    };
    use runmat_builtins::{builtin_catalog_entry_by_name, BuiltinInferenceRule};
    let missing = || {
        builtin_error(
            builtin,
            &ERROR_INTERNAL,
            "missing callable signal declaration",
        )
    };
    let entry = builtin_catalog_entry_by_name(builtin).ok_or_else(missing)?;
    let BuiltinInferenceRule::Identity(rule) = entry.contract.inference_rule else {
        return Err(missing());
    };
    let form = rule.function_signal().ok_or_else(missing)?;
    let shape = match form.shape {
        SampleShape::Scalar => SignalShape::Scalar,
        SampleShape::Vector3 => SignalShape::Vector3,
    };
    let names = FunctionSignalOptions::names(entry.descriptor, args.len()).ok_or_else(|| {
        builtin_error(
            builtin,
            &ERROR_INPUT,
            "fromFunction requires id, callable, domain, sampling and complete Name/Value pairs",
        )
    })?;
    if !entry.descriptor.accepts_counts(
        args.len(),
        crate::output_count::current_output_count().unwrap_or(1),
    ) {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "too many output arguments",
        ));
    }
    let id = super::signal_identifier(builtin, &args[0])?;
    let callable = portable_bound_callable(builtin, &args[1])?;
    let domain = super::super::generator_policies::domain_from_value(builtin, &args[2])?;
    let sampling = super::super::generator_policies::sampling_from_value(builtin, &args[3])?;
    validate_domain_sampling(builtin, &domain, &sampling)?;

    let mut arguments = Vec::new();
    let mut interpolation = SignalInterpolation::Linear;
    let mut extrapolation = SignalExtrapolation::Reject;
    let mut options = FunctionSignalOptions::default();
    for index in names {
        let name = super::signal_text(builtin, &args[index])?;
        let option = options
            .select(&name)
            .map_err(|message| builtin_error(builtin, &ERROR_INPUT, message))?;
        let value = &args[index + 1];
        match option {
            FunctionSignalOption::Arguments => arguments = generator_arguments(builtin, value)?,
            FunctionSignalOption::Interpolation => {
                interpolation =
                    super::super::signal_policies::interpolation_from_value(builtin, value)?
            }
            FunctionSignalOption::Extrapolation => {
                extrapolation =
                    super::super::signal_policies::extrapolation_from_value(builtin, value)?
            }
        }
    }

    let frame = matches!(shape, SignalShape::Vector3).then_some(CoordinateFrame::Global);
    let signal = wrap(Signal {
        signal_id: SignalId(id),
        shape,
        frame,
        representation: SignalRepresentation::Generator(SignalGenerator {
            invocation: runmat_analysis_core::GeneratorInvocation {
                callable: GeneratorCallable::BoundFunction {
                    function: bound_function_id(builtin, &callable)?,
                    display_name: callable.qualified_name.clone(),
                },
                arguments,
                effects: GeneratorEffectPolicy::Pure,
            },
            domain,
            sampling,
            interpolation,
            extrapolation,
        }),
        precision: SignalPrecision::Real64,
        evidence: SignalApproximationEvidence {
            max_absolute_error: None,
            max_relative_error: None,
            derivative_max_absolute_error: None,
            sample_count: 0,
        },
        provenance: SignalProvenance::Authored,
    });
    callable_signal_object(builtin, form.class.display_name(), signal, callable)
}

fn bound_function_id(
    builtin: &'static str,
    callable: &CallableValue,
) -> BuiltinResult<runmat_types::ProgramFunctionId> {
    let CallableOwner::Bound(origin) = callable.owner else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "signal callable is not semantically bound",
        ));
    };
    Ok(origin.function)
}

fn portable_bound_callable(builtin: &'static str, value: &Value) -> BuiltinResult<CallableValue> {
    let encoded = crate::execution::value_codec::encode_inline_value(value)
        .map_err(|error| builtin_error(builtin, &ERROR_INPUT, error.to_string()))?;
    let ValuePayload::Inline(encoded) = encoded else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "signal generator callable must be inline and portable",
        ));
    };
    let InlineValue::Callable(callable) = *encoded else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "signal generator must be a function handle or closure",
        ));
    };
    callable
        .validate_identity()
        .map_err(|error| builtin_error(builtin, &ERROR_INPUT, error.to_string()))?;
    if !matches!(callable.owner, CallableOwner::Bound(_)) {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "signal generator must be semantically bound to the executing RunMat program",
        ));
    }
    Ok(callable)
}

fn validate_domain_sampling(
    builtin: &'static str,
    domain: &GeneratorDomain,
    sampling: &SignalSamplingPolicy,
) -> BuiltinResult<()> {
    let first = match sampling {
        SignalSamplingPolicy::Uniform { start, .. }
        | SignalSamplingPolicy::Adaptive { start, .. } => *start,
        SignalSamplingPolicy::CanonicalPoints(points) => points[0],
    };
    if matches!(domain, GeneratorDomain::FrequencyHertz) && first < 0.0 {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "frequency-domain sampling cannot include negative frequencies",
        ));
    }
    Ok(())
}

fn generator_arguments(
    builtin: &'static str,
    value: &Value,
) -> BuiltinResult<Vec<GeneratorArgument>> {
    let Value::Cell(cell) = value else {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "Arguments must be a cell array so each callable argument has an explicit boundary",
        ));
    };
    cell.iter_column_major()
        .enumerate()
        .map(|(index, value)| generator_argument(builtin, index, value))
        .collect()
}

/// Generator arguments land on the FEA wire contract, so 64-bit integers are held to
/// its bound here, at authoring, rather than failing later when the signal is encoded.
fn wire_bounded<T: runmat_types::wire_integer::WireInteger>(
    builtin: &'static str,
    index: usize,
    value: T,
) -> BuiltinResult<T> {
    runmat_types::wire_integer::bounded(value).ok_or_else(|| {
        builtin_error(
            builtin,
            &ERROR_INPUT,
            format!(
                "Arguments entry {} integer {value} exceeds the FEA wire-contract bound of {} (2^53 - 1)",
                index + 1,
                runmat_types::wire_integer::MAX_WIRE_INTEGER
            ),
        )
    })
}

fn generator_argument(
    builtin: &'static str,
    index: usize,
    value: &Value,
) -> BuiltinResult<GeneratorArgument> {
    // Scalar integer tensors must keep their signedness and pass the
    // same wire bound as immediate integers before any f64 conversion.
    if matches!(value, Value::Int(_)) || matches!(value, Value::Tensor(t) if t.shape() == [1,1]) {
        if let Some(integer) = crate::builtins::common::tensor::scalar_integer_value(value) {
            return Ok(match &integer {
                IntValue::I8(value) => GeneratorArgument::SignedInteger(i64::from(*value)),
                IntValue::I16(value) => GeneratorArgument::SignedInteger(i64::from(*value)),
                IntValue::I32(value) => GeneratorArgument::SignedInteger(i64::from(*value)),
                IntValue::I64(value) => {
                    GeneratorArgument::SignedInteger(wire_bounded(builtin, index, *value)?)
                }
                IntValue::U8(value) => GeneratorArgument::UnsignedInteger(u64::from(*value)),
                IntValue::U16(value) => GeneratorArgument::UnsignedInteger(u64::from(*value)),
                IntValue::U32(value) => GeneratorArgument::UnsignedInteger(u64::from(*value)),
                IntValue::U64(value) => {
                    GeneratorArgument::UnsignedInteger(wire_bounded(builtin, index, *value)?)
                }
            });
        }
    }
    let argument = match value {
        Value::Bool(_) | Value::LogicalArray(_) => GeneratorArgument::Boolean(logical_from_value(builtin,value)?),
        Value::Num(value) if value.is_finite() => GeneratorArgument::Real(*value),
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) =>
            GeneratorArgument::Text(super::signal_text(builtin,value)?),
        Value::Tensor(_) => GeneratorArgument::RealVector(finite_numeric_vector(
            builtin,
            value,
            "Arguments entry",
        )?),
        _ => {
            return Err(builtin_error(
                builtin,
                &ERROR_INPUT,
                format!(
                    "Arguments entry {} must be a finite real scalar/vector, exact integer, logical scalar, or text scalar",
                    index + 1
                ),
            ))
        }
    };
    Ok(argument)
}

pub(super) fn callable_builtin(class_name: &str) -> &'static str {
    match class_name {
        DISPLACEMENT_SIGNAL_CLASS => "fea.DisplacementSignal.fromFunction",
        ROTATION_SIGNAL_CLASS => "fea.RotationSignal.fromFunction",
        VELOCITY_SIGNAL_CLASS => "fea.VelocitySignal.fromFunction",
        ACCELERATION_SIGNAL_CLASS => "fea.AccelerationSignal.fromFunction",
        ANGULAR_VELOCITY_SIGNAL_CLASS => "fea.AngularVelocitySignal.fromFunction",
        ANGULAR_ACCELERATION_SIGNAL_CLASS => "fea.AngularAccelerationSignal.fromFunction",
        FORCE_SIGNAL_CLASS => "fea.ForceSignal.fromFunction",
        MOMENT_SIGNAL_CLASS => "fea.MomentSignal.fromFunction",
        TRACTION_SIGNAL_CLASS => "fea.TractionSignal.fromFunction",
        PRESSURE_SIGNAL_CLASS => "fea.PressureSignal.fromFunction",
        BODY_FORCE_SIGNAL_CLASS => "fea.BodyForceSignal.fromFunction",
        TEMPERATURE_SIGNAL_CLASS => "fea.TemperatureSignal.fromFunction",
        TEMPERATURE_DIFFERENCE_SIGNAL_CLASS => "fea.TemperatureDifferenceSignal.fromFunction",
        HEAT_FLUX_SIGNAL_CLASS => "fea.HeatFluxSignal.fromFunction",
        HEAT_GENERATION_SIGNAL_CLASS => "fea.HeatGenerationSignal.fromFunction",
        ELECTRIC_POTENTIAL_SIGNAL_CLASS => "fea.ElectricPotentialSignal.fromFunction",
        ELECTRIC_CURRENT_SIGNAL_CLASS => "fea.ElectricCurrentSignal.fromFunction",
        ELECTRIC_CHARGE_SIGNAL_CLASS => "fea.ElectricChargeSignal.fromFunction",
        CURRENT_DENSITY_SIGNAL_CLASS => "fea.CurrentDensitySignal.fromFunction",
        CHARGE_DENSITY_SIGNAL_CLASS => "fea.ChargeDensitySignal.fromFunction",
        MAGNETIC_VECTOR_POTENTIAL_SIGNAL_CLASS => "fea.MagneticVectorPotentialSignal.fromFunction",
        MASS_FLOW_SIGNAL_CLASS => "fea.MassFlowSignal.fromFunction",
        VOLUME_FLOW_SIGNAL_CLASS => "fea.VolumeFlowSignal.fromFunction",
        _ => unreachable!("signal schemas contain only known classes"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::fea::generator_policies::{time_domain, uniform_sampling};
    use futures::executor::block_on;
    use runmat_value::{CellArray, Closure};

    #[test]
    fn registered_callable_signals_match_forms_and_forward_arguments_in_column_order() {
        use crate::builtins::fea::signal_policies::{
            extrapolation_hold_endpoint, interpolation_left_endpoint,
        };
        use crate::value_fact::value_fact;
        use runmat_builtins::{
            builtin_catalog_entry_by_name, infer_catalog_call, BuiltinInferenceRule,
        };
        use runmat_types::{
            CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
            ValueKindFact,
        };
        use runmat_value::{LogicalArray, StringArray};
        ensure_value_classes_registered();
        let (callable, _catalog) =
            crate::builtins::fea::test_support::portable_closure_fixture("anonymous#7", 7, vec![]);
        let text = |s: &str| Value::String(s.into());
        let base = vec![
            text("pulse"),
            callable,
            block_on(time_domain()).unwrap(),
            block_on(uniform_sampling(
                Value::Num(0.),
                Value::Num(1.),
                Value::Num(3.),
            ))
            .unwrap(),
        ];
        let arguments = Value::Cell(
            CellArray::from_column_major(
                vec![
                    Value::Num(4.),
                    Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
                    Value::StringArray(StringArray::new_2d(vec!["test".into()], 1, 1).unwrap()),
                    Value::Tensor(
                        Tensor::new_integer(
                            runmat_value::IntegerStorage::I32(vec![-2]),
                            vec![1, 1],
                        )
                        .unwrap(),
                    ),
                ],
                vec![2, 2],
            )
            .unwrap(),
        );
        let options = [
            text("Extrapolation"),
            block_on(extrapolation_hold_endpoint()).unwrap(),
            text("argu-ments"),
            arguments,
            text("Interpolation"),
            block_on(interpolation_left_endpoint()).unwrap(),
        ];
        for (class, _, _, _) in signal_schemas() {
            let name = callable_builtin(class);
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            let BuiltinInferenceRule::Identity(rule) = entry.contract.inference_rule else {
                panic!("{name}")
            };
            let form = rule.function_signal().unwrap();
            assert_eq!(form.class.display_name(), class);
            let check = |args: &[Value], n, accepted| {
                let literals = args
                    .iter()
                    .map(|value| match value {
                        Value::String(text) => {
                            LiteralValue::String(text.as_str().unwrap().to_owned())
                        }
                        _ => LiteralValue::Unknown,
                    })
                    .collect();
                let inferred = infer_catalog_call(
                    entry,
                    &CallRequest {
                        arguments: args.iter().map(value_fact).collect(),
                        literals: LiteralContext::new(literals),
                        outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
                    },
                );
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
                    assert_eq!(result.value().len(), 1);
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
                    let runtime = runtime_signal_from_value("test", value).unwrap();
                    use runmat_builtins::fea_contract::policy_choices::inference::SignalShape as Shape;
                    assert!(matches!(
                        (form.shape, runtime.signal.shape()),
                        (Shape::Scalar, SignalShape::Scalar)
                            | (Shape::Vector3, SignalShape::Vector3)
                    ));
                    let generator = runtime.signal.generator().unwrap();
                    assert_eq!(
                        generator.interpolation,
                        if args.len() == 10 {
                            SignalInterpolation::LeftEndpoint
                        } else {
                            SignalInterpolation::Linear
                        }
                    );
                    assert_eq!(
                        generator.extrapolation,
                        if args.len() >= 6 {
                            SignalExtrapolation::HoldEndpoint
                        } else {
                            SignalExtrapolation::Reject
                        }
                    );
                    if args.len() >= 8 {
                        assert_eq!(
                            generator.invocation.arguments,
                            vec![
                                GeneratorArgument::Real(4.),
                                GeneratorArgument::Boolean(true),
                                GeneratorArgument::Text("test".into()),
                                GeneratorArgument::SignedInteger(-2)
                            ]
                        );
                    } else {
                        assert!(generator.invocation.arguments.is_empty());
                    }
                }
            };
            for id in [Value::Num(7.), Value::Bool(false), text(" "), text("")] {
                let mut invalid = base.clone();
                invalid[0] = id;
                check(&invalid, 1, false);
            }
            let mut args = base.clone();
            args.extend_from_slice(&options);
            for count in 3..=10 {
                check(&args[..count], 1, count % 2 == 0);
            }
            check(&args, 0, true);
            check(&args, 2, false);
            for option in [4, 6, 8] {
                let mut invalid = args.clone();
                invalid[option + 1] = Value::Bool(true);
                check(&invalid, 1, false);
                invalid[option] = Value::Num(1.);
                check(&invalid, 1, false);
            }
            args[8] = text("ARGUMENTS");
            args[9] = args[7].clone();
            check(&args, 1, false);
            args[8] = text("Tolerance");
            check(&args, 1, false);
            args[7] = Value::Cell(
                CellArray::new(
                    vec![Value::Tensor(Tensor::new_2d(vec![1.; 4], 2, 2).unwrap())],
                    1,
                    1,
                )
                .unwrap(),
            );
            check(&args[..8], 1, false);
            args.swap(2, 3);
            check(&args[..4], 1, false);
        }
    }

    #[test]
    fn generator_arguments_are_held_to_the_wire_bound_at_authoring() {
        let bound = runmat_types::wire_integer::MAX_WIRE_INTEGER;
        assert!(generator_argument("test", 0, &Value::Int(IntValue::U64(bound))).is_ok());
        let unsigned = |n| {
            Value::Tensor(
                Tensor::new_integer(runmat_value::IntegerStorage::U64(vec![n]), vec![1, 1])
                    .unwrap(),
            )
        };
        let signed = |n| {
            Value::Tensor(
                Tensor::new_integer(runmat_value::IntegerStorage::I64(vec![n]), vec![1, 1])
                    .unwrap(),
            )
        };
        assert_eq!(
            generator_argument("test", 0, &unsigned(bound)).unwrap(),
            GeneratorArgument::UnsignedInteger(bound)
        );
        assert_eq!(
            generator_argument("test", 0, &signed(-(bound as i64))).unwrap(),
            GeneratorArgument::SignedInteger(-(bound as i64))
        );
        for value in [
            unsigned(bound + 1),
            unsigned(u64::MAX),
            signed(i64::MIN),
            Value::Int(IntValue::U64(bound + 1)),
            Value::Int(IntValue::U64(u64::MAX)),
            Value::Int(IntValue::I64(i64::MIN)),
        ] {
            assert_eq!(
                generator_argument("test", 0, &value)
                    .unwrap_err()
                    .identifier(),
                Some("RunMat:fea:InvalidInput")
            );
        }
    }

    #[test]
    fn callable_constructor_freezes_captures_and_exact_argument_kinds() {
        let domain = block_on(time_domain()).unwrap();
        let sampling = block_on(uniform_sampling(
            Value::Num(0.0),
            Value::Num(1.0),
            Value::Int(IntValue::U64(3)),
        ))
        .unwrap();
        let (callable, _catalog) = crate::builtins::fea::test_support::portable_closure_fixture(
            "anonymous#7",
            7,
            vec![Value::Tensor(
                Tensor::new_2d(vec![1.0, 2.0, 3.0], 3, 1).unwrap(),
            )],
        );
        let arguments = Value::Cell(
            CellArray::new(
                vec![
                    Value::Int(IntValue::U64(runmat_types::wire_integer::MAX_WIRE_INTEGER)),
                    Value::String("pulse".into()),
                ],
                1,
                2,
            )
            .unwrap(),
        );
        let signal = block_on(acceleration(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("base".into()),
                callable,
                domain,
                sampling,
                Value::String("Arguments".into()),
                arguments,
            ]),
        ))
        .unwrap();
        let runtime = runtime_signal_from_value("test", &signal).unwrap();
        let generator = runtime.signal.generator().unwrap();
        assert_eq!(
            generator.invocation.callable,
            GeneratorCallable::BoundFunction {
                function: runmat_types::ProgramFunctionId(7),
                display_name: "anonymous#7".into(),
            }
        );
        assert_eq!(
            generator.invocation.arguments,
            vec![
                GeneratorArgument::UnsignedInteger(runmat_types::wire_integer::MAX_WIRE_INTEGER),
                GeneratorArgument::Text("pulse".into())
            ]
        );
        let binding = runtime.frozen_generator.as_ref().unwrap();
        assert_eq!(binding.callable.captures.len(), 1);
        assert!(matches!(
            binding.callable.owner,
            CallableOwner::Bound(origin) if origin.function == runmat_types::ProgramFunctionId(7)
        ));

        let encoded = crate::execution::value_codec::encode_inline_value(&signal).unwrap();
        let decoded = crate::execution::value_codec::decode_inline_value(&encoded).unwrap();
        assert_eq!(
            runtime_signal_from_value("test", &decoded).unwrap(),
            runtime
        );
    }

    #[test]
    fn callable_constructor_rejects_workspace_and_nonportable_captures() {
        let domain = block_on(time_domain()).unwrap();
        let sampling = block_on(uniform_sampling(
            Value::Num(0.0),
            Value::Num(1.0),
            Value::Int(IntValue::U64(3)),
        ))
        .unwrap();
        assert!(block_on(acceleration(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("base".into()),
                Value::FunctionHandle("loads.pulse".into()),
                domain.clone(),
                sampling.clone(),
            ])
        ))
        .is_err());
        assert!(block_on(acceleration(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("base".into()),
                Value::Closure(Closure::new(
                    "loads.pulse".into(),
                    Some(crate::user_functions::test_support::exact_portable_binding(
                        8,
                        "fea rejected mutable capture fixture"
                    )),
                    runmat_types::FunctionSourceRole::Anonymous,
                    None,
                    vec![Value::ClassRef("mutable.SessionObject".into())],
                    None,
                )),
                domain,
                sampling,
            ])
        ))
        .is_err());
    }
}
