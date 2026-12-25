//! Typed initial values reuse shared field admission and quantity-aware samplers.
use super::*;
use crate::{execution::InitialFieldBinding, topology::AnalysisProjection};
use runmat_analysis_core::{
    CoordinateFrame, InitialConditionValue, InitialValue, PhysicalSignal, PrescribedValue,
    Pressure, Velocity,
};
pub(super) enum Vector<'a> {
    Uniform([f64; 3]),
    Field(&'a [f64]),
}
impl Vector<'_> {
    pub fn at(&self, n: usize) -> Result<[f64; 3], Error> {
        match self {
            Self::Uniform(v) => Ok(*v),
            Self::Field(v) => {
                let row = v
                    .get(n * 3..n * 3 + 3)
                    .ok_or(Error::Invalid("initial vector row"))?;
                Ok([row[0], row[1], row[2]])
            }
        }
    }
}
pub(super) enum Scalar<'a> {
    Uniform(f64),
    Field(&'a [f64]),
}
impl Scalar<'_> {
    pub fn at(&self, n: usize) -> Result<f64, Error> {
        match self {
            Self::Uniform(v) => Ok(*v),
            Self::Field(v) => v
                .get(n)
                .copied()
                .ok_or(Error::Invalid("initial scalar row")),
        }
    }
}
fn field<'a>(
    condition: &InitialCondition,
    source: &AnalysisProjection,
    fields: &'a [InitialFieldBinding],
) -> Result<&'a [f64], Error> {
    let reference = condition.field_artifact_ref().ok_or(Error::Invalid(
        "missing original initial artifact declaration",
    ))?;
    let binding = fields
        .iter()
        .find(|f| f.reference() == reference)
        .ok_or(Error::Invalid("missing original initial artifact"))?;
    binding
        .admit(
            condition,
            runmat_execution::Digest::from_bytes(*source.mesh_digest.bytes()),
            source.nodes.len(),
        )
        .map(|f| f.values())
        .map_err(|e| Error::InputRealization(e.to_string()))
}
pub(super) fn velocity<'a>(
    model: &AnalysisModel,
    c: &InitialConditionValue<Velocity>,
    condition: &InitialCondition,
    source: &AnalysisProjection,
    fields: &'a [InitialFieldBinding],
) -> Result<Vector<'a>, Error> {
    if c.frame != CoordinateFrame::Global {
        return Err(Error::Unsupported("initial velocity frame"));
    }
    let v = match &c.value {
        InitialValue::FieldArtifact(_) => {
            return Ok(Vector::Field(field(condition, source, fields)?))
        }
        InitialValue::UniformVector3(v) => v.map(|v| v.canonical_value()),
        InitialValue::SignalSample {
            signal_id,
            abscissa,
            approach,
        } => {
            let prescribed = PrescribedValue::<[Velocity; 3]>::Signal(signal_id.clone());
            let Some(PhysicalSignal::Velocity(s)) = prescribed.signal(&model.signals) else {
                return Err(Error::Invalid("initial velocity signal quantity/identity"));
            };
            let point = crate::excitation::initial_signal_sample_point(
                &s.representation,
                *abscissa,
                *approach,
            )
            .map_err(|e| Error::InputRealization(e.to_string()))?;
            let v =
                crate::excitation::sample_prescribed_velocity(&prescribed, &model.signals, point)
                    .map_err(|e| Error::InputRealization(e.to_string()))?;
            if v.imaginary != [0.; 3] {
                return Err(Error::Unsupported("complex initial velocity"));
            }
            v.real
        }
        _ => {
            return Err(Error::Unsupported(
                "initial velocity requires original vector",
            ))
        }
    };
    if v.iter().any(|x| !x.is_finite()) {
        return Err(Error::Invalid("nonfinite initial velocity"));
    }
    Ok(Vector::Uniform(v))
}
pub(super) fn pressure<'a>(
    model: &AnalysisModel,
    c: &InitialConditionValue<Pressure>,
    condition: &InitialCondition,
    source: &AnalysisProjection,
    fields: &'a [InitialFieldBinding],
) -> Result<Scalar<'a>, Error> {
    if c.frame != CoordinateFrame::Global {
        return Err(Error::Unsupported("initial pressure frame"));
    }
    let v = match &c.value {
        InitialValue::FieldArtifact(_) => {
            return Ok(Scalar::Field(field(condition, source, fields)?))
        }
        InitialValue::Uniform(v) => v.canonical_value(),
        InitialValue::SignalSample {
            signal_id,
            abscissa,
            approach,
        } => {
            let mut matching = model.signals.iter().filter(|s| s.signal_id() == signal_id);
            let Some(PhysicalSignal::Pressure(s)) =
                matching.next().filter(|_| matching.next().is_none())
            else {
                return Err(Error::Invalid("initial pressure signal quantity/identity"));
            };
            let point = crate::excitation::initial_signal_sample_point(
                &s.representation,
                *abscissa,
                *approach,
            )
            .map_err(|e| Error::InputRealization(e.to_string()))?;
            let v = crate::excitation::sample_prescribed_pressure(
                &PrescribedValue::Signal(signal_id.clone()),
                &model.signals,
                point,
            )
            .map_err(|e| Error::InputRealization(e.to_string()))?;
            if v.imaginary != 0. {
                return Err(Error::Unsupported("complex initial pressure"));
            }
            v.real
        }
        _ => {
            return Err(Error::Unsupported(
                "initial pressure requires original scalar",
            ))
        }
    };
    if !v.is_finite() {
        return Err(Error::Invalid("nonfinite initial pressure"));
    }
    Ok(Scalar::Uniform(v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_analysis_core::*;

    fn history<Q>(
        shape: SignalShape,
        frame: Option<CoordinateFrame>,
        value: impl Fn(f64) -> SignalValue<Q>,
    ) -> Signal<Q> {
        Signal {
            signal_id: SignalId("history".into()),
            shape,
            frame,
            representation: SignalRepresentation::Tabulated(TabulatedSignal {
                domain: TabulatedSignalDomain::TimeSeconds,
                knots: [0.0, 1.0, 2.0]
                    .map(|time| SignalKnot::continuous(time, SignalOrdinate::Real(value(time))))
                    .into(),
                interpolation: SignalInterpolation::Linear,
                extrapolation: SignalExtrapolation::HoldEndpoint,
            }),
            precision: SignalPrecision::Real64,
            evidence: SignalApproximationEvidence {
                max_absolute_error: Some(0.0),
                max_relative_error: Some(0.0),
                derivative_max_absolute_error: None,
                sample_count: 3,
            },
            provenance: SignalProvenance::Authored,
        }
    }

    fn condition<Q>(abscissa: f64, approach: SignalSampleApproach) -> InitialConditionValue<Q> {
        InitialConditionValue {
            initial_condition_id: "sampled".into(),
            target: InitialConditionTarget::WholeModel,
            frame: CoordinateFrame::Global,
            value: InitialValue::SignalSample {
                signal_id: SignalId("history".into()),
                abscissa,
                approach,
            },
            applies_before_step_id: "advance".into(),
        }
    }

    #[test]
    fn an_authored_one_sided_sample_needs_a_knot_with_that_side() {
        let mut model =
            crate::fixtures::fixture_model(crate::fixtures::FixtureId::CantileverLinearStatic);
        let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
            runmat_meshing_core::ElementOrder::Tet4,
        );
        let source = AnalysisProjection::derive(&mesh).unwrap();
        for (abscissa, approach, message) in [
            (
                0.5,
                SignalSampleApproach::LeftLimit,
                "requires an exact knot abscissa",
            ),
            (
                0.0,
                SignalSampleApproach::LeftLimit,
                "does not exist at the domain endpoint",
            ),
            (
                2.0,
                SignalSampleApproach::RightLimit,
                "does not exist at the domain endpoint",
            ),
        ] {
            model.signals = vec![PhysicalSignal::Velocity(history(
                SignalShape::Vector3,
                Some(CoordinateFrame::Global),
                |value| SignalValue::Vector3([Velocity::new(value); 3]),
            ))];
            let sampled = condition(abscissa, approach);
            let owner = InitialCondition::Velocity(sampled.clone());
            let Err(error) = velocity(&model, &sampled, &owner, &source, &[]) else {
                panic!("velocity at {abscissa} s");
            };
            assert!(error.to_string().contains(message), "{error}");

            model.signals = vec![PhysicalSignal::Pressure(history(
                SignalShape::Scalar,
                None,
                |value| SignalValue::Scalar(Pressure::new(value)),
            ))];
            let sampled = condition(abscissa, approach);
            let owner = InitialCondition::FluidPressure(sampled.clone());
            let Err(error) = pressure(&model, &sampled, &owner, &source, &[]) else {
                panic!("pressure at {abscissa} s");
            };
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}
