use super::*;
use runmat_builtins::fea_contract::policy_choices::inference::{
    SignalForm, SignalShape as SampleShape,
};

fn time_signal<Q>(
    id: String,
    shape: SignalShape,
    times: Vec<f64>,
    values: Vec<SignalOrdinate<Q>>,
    interpolation: SignalInterpolation,
    extrapolation: SignalExtrapolation,
    wrap: impl FnOnce(Signal<Q>) -> PhysicalSignal,
) -> BuiltinResult<PhysicalSignal> {
    if !runmat_builtins::fea_contract::policy_types::inference::VectorRule::SamplingPoints
        .accepts(&times)
    {
        return Err(builtin_error(
            "FEA time signal",
            &ERROR_INPUT,
            "time samples must contain at least two strictly increasing values",
        ));
    }
    let sample_count = values.len();
    let frame = matches!(shape, SignalShape::Vector3).then_some(CoordinateFrame::Global);
    Ok(wrap(Signal {
        signal_id: SignalId(id),
        shape,
        frame,
        representation: SignalRepresentation::Tabulated(TabulatedSignal {
            domain: TabulatedSignalDomain::TimeSeconds,
            knots: times
                .into_iter()
                .zip(values)
                .map(|(abscissa, value)| SignalKnot::continuous(abscissa, value))
                .collect(),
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
    }))
}

pub(super) fn policies(
    builtin: &'static str,
    interpolation: &Value,
    extrapolation: &Value,
) -> BuiltinResult<(SignalInterpolation, SignalExtrapolation)> {
    Ok((
        super::signal_policies::interpolation_from_value(builtin, interpolation)?,
        super::signal_policies::extrapolation_from_value(builtin, extrapolation)?,
    ))
}

fn sample_form(name: &'static str) -> BuiltinResult<&'static SignalForm> {
    use runmat_builtins::{builtin_catalog_entry_by_name, BuiltinInferenceRule};
    let missing = || builtin_error(name, &ERROR_INTERNAL, "missing sampled signal declaration");
    let entry = builtin_catalog_entry_by_name(name).ok_or_else(missing)?;
    let BuiltinInferenceRule::Identity(rule) = entry.contract.inference_rule else {
        return Err(missing());
    };
    if !entry
        .descriptor
        .accepts_counts(5, crate::output_count::current_output_count().unwrap_or(1))
    {
        return Err(builtin_error(
            name,
            &ERROR_INPUT,
            "too many output arguments",
        ));
    }
    rule.time_samples().ok_or_else(missing)
}

fn scalar_samples(
    name: &'static str,
    value: &Value,
    label: &str,
    count: Option<usize>,
) -> BuiltinResult<Vec<f64>> {
    let layout = match value {
        Value::Tensor(tensor) => match tensor.shape() {
            [rows, cols] => SampleShape::Scalar.layout(Some(*rows), Some(*cols), count),
            _ => None,
        },
        _ => None,
    };
    if layout.is_some() {
        return finite_numeric_vector(name, value, label);
    }
    Err(builtin_error(
        name,
        &ERROR_INPUT,
        if count.is_some() {
            "values must contain one scalar sample for each time"
        } else {
            "times must be a vector of at least two samples"
        },
    ))
}

macro_rules! sampled_signal {
    ($function:ident, $builtin:literal, $quantity:ty, $variant:path $(,)?) => {
        #[runtime_builtin(
                                    name = $builtin,
                                    binding_variant = "default",
                                    builtin_path = "crate::builtins::fea::signals::time_samples"
                                )]
        pub async fn $function(
            id: Value,
            times: Value,
            values: Value,
            interpolation: Value,
            extrapolation: Value,
        ) -> BuiltinResult<Value> {
            let form = sample_form($builtin)?;
            let id=signal_identifier($builtin,&id)?;
            let times = scalar_samples($builtin, &times, "times", None)?;
            let (shape, ordinates) = match form.shape {
                SampleShape::Scalar => (
                    SignalShape::Scalar,
                    scalar_samples($builtin, &values, "values", Some(times.len()))?
                        .into_iter()
                        .map(|v| SignalOrdinate::Real(SignalValue::Scalar(<$quantity>::new(v))))
                        .collect(),
                ),
                SampleShape::Vector3 => (
                    SignalShape::Vector3,
                    finite_numeric_vector3_samples($builtin, &values, times.len(), "values")?
                        .into_iter()
                        .map(|sample| {
                            SignalOrdinate::Real(SignalValue::Vector3(sample.map(<$quantity>::new)))
                        })
                        .collect(),
                ),
            };
            let (interpolation, extrapolation) =
                policies($builtin, &interpolation, &extrapolation)?;
            let signal = time_signal(
                id,
                shape,
                times,
                ordinates,
                interpolation,
                extrapolation,
                $variant,
            )?;
            signal_object($builtin, form.class.display_name(), signal)
        }
    };
}

sampled_signal!(
    displacement_time_samples,
    "fea.DisplacementSignal.fromTimeSamples",
    Displacement,
    PhysicalSignal::Displacement,
);
sampled_signal!(
    rotation_time_samples,
    "fea.RotationSignal.fromTimeSamples",
    Rotation,
    PhysicalSignal::Rotation,
);
sampled_signal!(
    velocity_time_samples,
    "fea.VelocitySignal.fromTimeSamples",
    Velocity,
    PhysicalSignal::Velocity,
);
sampled_signal!(
    acceleration_time_samples,
    "fea.AccelerationSignal.fromTimeSamples",
    Acceleration,
    PhysicalSignal::Acceleration,
);
sampled_signal!(
    angular_velocity_time_samples,
    "fea.AngularVelocitySignal.fromTimeSamples",
    AngularVelocity,
    PhysicalSignal::AngularVelocity,
);
sampled_signal!(
    angular_acceleration_time_samples,
    "fea.AngularAccelerationSignal.fromTimeSamples",
    AngularAcceleration,
    PhysicalSignal::AngularAcceleration,
);
sampled_signal!(
    force_time_samples,
    "fea.ForceSignal.fromTimeSamples",
    Force,
    PhysicalSignal::Force,
);
sampled_signal!(
    moment_time_samples,
    "fea.MomentSignal.fromTimeSamples",
    Moment,
    PhysicalSignal::Moment,
);
sampled_signal!(
    traction_time_samples,
    "fea.TractionSignal.fromTimeSamples",
    Traction,
    PhysicalSignal::Traction,
);
sampled_signal!(
    pressure_time_samples,
    "fea.PressureSignal.fromTimeSamples",
    Pressure,
    PhysicalSignal::Pressure,
);
sampled_signal!(
    body_force_time_samples,
    "fea.BodyForceSignal.fromTimeSamples",
    BodyForceDensity,
    PhysicalSignal::BodyForceDensity,
);
sampled_signal!(
    temperature_time_samples,
    "fea.TemperatureSignal.fromTimeSamples",
    Temperature,
    PhysicalSignal::Temperature,
);
sampled_signal!(
    temperature_difference_time_samples,
    "fea.TemperatureDifferenceSignal.fromTimeSamples",
    TemperatureDifference,
    PhysicalSignal::TemperatureDifference,
);
sampled_signal!(
    heat_flux_time_samples,
    "fea.HeatFluxSignal.fromTimeSamples",
    HeatFlux,
    PhysicalSignal::HeatFlux,
);
sampled_signal!(
    heat_generation_time_samples,
    "fea.HeatGenerationSignal.fromTimeSamples",
    HeatGenerationDensity,
    PhysicalSignal::HeatGenerationDensity,
);
sampled_signal!(
    electric_potential_time_samples,
    "fea.ElectricPotentialSignal.fromTimeSamples",
    ElectricPotential,
    PhysicalSignal::ElectricPotential,
);
sampled_signal!(
    electric_current_time_samples,
    "fea.ElectricCurrentSignal.fromTimeSamples",
    ElectricCurrent,
    PhysicalSignal::ElectricCurrent,
);
sampled_signal!(
    electric_charge_time_samples,
    "fea.ElectricChargeSignal.fromTimeSamples",
    ElectricCharge,
    PhysicalSignal::ElectricCharge,
);
sampled_signal!(
    current_density_time_samples,
    "fea.CurrentDensitySignal.fromTimeSamples",
    ElectricCurrentDensity,
    PhysicalSignal::ElectricCurrentDensity,
);
sampled_signal!(
    charge_density_time_samples,
    "fea.ChargeDensitySignal.fromTimeSamples",
    ElectricChargeDensity,
    PhysicalSignal::ElectricChargeDensity,
);
sampled_signal!(
    magnetic_vector_potential_time_samples,
    "fea.MagneticVectorPotentialSignal.fromTimeSamples",
    MagneticVectorPotential,
    PhysicalSignal::MagneticVectorPotential,
);
sampled_signal!(
    mass_flow_time_samples,
    "fea.MassFlowSignal.fromTimeSamples",
    MassFlowRate,
    PhysicalSignal::MassFlowRate,
);
sampled_signal!(
    volume_flow_time_samples,
    "fea.VolumeFlowSignal.fromTimeSamples",
    VolumeFlowRate,
    PhysicalSignal::VolumeFlowRate,
);
