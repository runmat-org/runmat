//! Partition authored outputs by the analysis field they ultimately read, for executing one
//! authored study as several analyses (each publishes only the outputs it can produce).
use super::{AssessedOutput, AuthoredOutput, AuthoredOutputExpression};
use crate::{AuthoredAssessment, ObservationQuantity};

impl AuthoredOutputExpression {
    /// The analysis field this expression reads, or the output it references.
    fn root(&self) -> Result<(&str, ObservationQuantity), &str> {
        match self {
            Self::AnalysisField {
                step_id, quantity, ..
            }
            | Self::LineParameter {
                step_id, quantity, ..
            } => Ok((step_id, *quantity)),
            Self::OutputReference { output_id } => Err(output_id),
            Self::Projection { source, .. }
            | Self::Recovery { source, .. }
            | Self::SpatialReduction { source, .. }
            | Self::PortReduction { source, .. }
            | Self::SpatialSelection { source, .. }
            | Self::Interpolation { source, .. }
            | Self::Sampling { source, .. }
            | Self::SeriesReduction { source, .. } => source.root(),
        }
    }
}

/// Analysis step and field quantity an output ultimately reads, following output references.
pub fn authored_output_root(
    outputs: &[AuthoredOutput],
    output_id: &str,
) -> Option<(String, ObservationQuantity)> {
    let mut visited = std::collections::BTreeSet::new();
    let mut current = outputs.iter().find(|o| o.output_id == output_id)?;
    loop {
        if !visited.insert(current.output_id.as_str()) {
            return None;
        }
        match current.expression.root() {
            Ok((step, quantity)) => return Some((step.to_string(), quantity)),
            Err(next) => current = outputs.iter().find(|o| o.output_id == next)?,
        }
    }
}

/// The projection `output_id` reads its field through, following output references and looking
/// through reductions, recovery and sampling. The magnitude of one axis of a complex vector is that
/// axis's amplitude, which a view of the axis shows, so it reads the axis. (Of a real vector it would
/// be a size without the sign the view shows; the language has no such output.) `None` when the output
/// isn't found, reads no analysis field, or projects its field more than once in another way.
pub fn assessed_output(outputs: &[AuthoredOutput], output_id: &str) -> Option<AssessedOutput> {
    use crate::AuthoredFieldProjection as P;
    use AuthoredOutputExpression as E;
    let find = |id: &str| outputs.iter().find(|output| output.output_id == id);
    let mut visited = std::collections::BTreeSet::from([output_id]);
    let mut expression = &find(output_id)?.expression;
    let mut projection = None;
    loop {
        expression = match expression {
            E::AnalysisField { quantity, .. } => {
                return Some(AssessedOutput {
                    output_id: output_id.to_string(),
                    quantity: *quantity,
                    projection,
                })
            }
            E::LineParameter { .. } => return None,
            E::OutputReference { output_id } => {
                if !visited.insert(output_id) {
                    return None;
                }
                &find(output_id)?.expression
            }
            E::Projection {
                projection: read,
                source,
            } => {
                projection = match (projection, read) {
                    (None, read) => Some(*read),
                    (Some(P::Magnitude), P::Component(_)) => Some(*read),
                    (Some(_), _) => return None,
                };
                source
            }
            E::Recovery { source, .. }
            | E::SpatialReduction { source, .. }
            | E::PortReduction { source, .. }
            | E::SpatialSelection { source, .. }
            | E::Interpolation { source, .. }
            | E::Sampling { source, .. }
            | E::SeriesReduction { source, .. } => source,
        };
    }
}

/// Keep the outputs whose root field satisfies `keep`, and the assessments of kept outputs.
pub fn retain_authored_outputs(
    outputs: &mut Vec<AuthoredOutput>,
    assessments: &mut Vec<AuthoredAssessment>,
    keep: impl Fn(&str, ObservationQuantity) -> bool,
) {
    let all = outputs.clone();
    outputs.retain(|output| {
        authored_output_root(&all, &output.output_id)
            .is_some_and(|(step, quantity)| keep(&step, quantity))
    });
    let kept: std::collections::BTreeSet<_> = outputs.iter().map(|o| o.output_id.clone()).collect();
    assessments.retain(|assessment| kept.contains(&assessment.output_id));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AuthoredExtremaTiePolicy, AuthoredFieldProjection as P, AuthoredOutputPolicy,
        AuthoredPrincipalSelection as Which, AuthoredRegionSource, AuthoredSpatialReduction,
        AuthoredVectorComponent as Axis, FieldLocation, ObservationComponent as C,
    };

    fn output(id: &str, expression: AuthoredOutputExpression) -> AuthoredOutput {
        AuthoredOutput {
            output_id: id.into(),
            expression,
            policy: AuthoredOutputPolicy::default(),
        }
    }

    fn field(quantity: ObservationQuantity) -> AuthoredOutputExpression {
        AuthoredOutputExpression::AnalysisField {
            step_id: "static".into(),
            quantity,
            location: FieldLocation::Node,
        }
    }

    fn projected(projection: P, source: AuthoredOutputExpression) -> AuthoredOutputExpression {
        AuthoredOutputExpression::Projection {
            projection,
            source: Box::new(source),
        }
    }

    fn largest(source: AuthoredOutputExpression) -> AuthoredOutputExpression {
        AuthoredOutputExpression::SpatialReduction {
            reduction: AuthoredSpatialReduction::Maximum,
            source: Box::new(source),
            target: AuthoredRegionSource::ModelInput(crate::AuthoredModelInputRef {
                input_id: "part".into(),
                value_type: crate::AuthoredInputType::Boolean,
            }),
            ties: AuthoredExtremaTiePolicy::FirstCanonical,
        }
    }

    fn reference(id: &str) -> AuthoredOutputExpression {
        AuthoredOutputExpression::OutputReference {
            output_id: id.into(),
        }
    }

    #[test]
    fn an_assessed_output_names_the_projection_it_reads() {
        use ObservationQuantity::{Displacement, Stress};
        for (projection, component) in [
            (P::Magnitude, Some(C::Magnitude)),
            (P::Component(Axis::X), Some(C::X)),
            (P::Component(Axis::Y), Some(C::Y)),
            (P::Component(Axis::Z), Some(C::Z)),
            (P::VonMises, Some(C::VonMises)),
            (P::Principal(Which::Maximum), Some(C::MaximumPrincipal)),
            (P::Principal(Which::Minimum), Some(C::MinimumPrincipal)),
            (P::Real, None),
            (P::Phase, None),
        ] {
            let peak = output("peak", largest(projected(projection, field(Stress))));
            let read = assessed_output(&[peak], "peak").unwrap();
            assert_eq!((read.quantity, read.projection), (Stress, Some(projection)));
            assert_eq!(projection.component(), component);
        }
        let outputs = [
            output("u", field(Displacement)),
            output("uz", projected(P::Component(Axis::Z), reference("u"))),
            output("sag", largest(reference("uz"))),
            output(
                "amplitude",
                largest(projected(P::Magnitude, reference("uz"))),
            ),
            output("real", largest(projected(P::Real, reference("uz")))),
            output("twice", projected(P::Component(Axis::Z), reference("uz"))),
            output("loop", reference("loop")),
        ];
        let read = |id: &str| assessed_output(&outputs, id).map(|output| output.projection);
        // Through a reference to a projected output, and to a field with none.
        assert_eq!(read("sag"), Some(Some(P::Component(Axis::Z))));
        assert_eq!(read("u"), Some(None));
        // The amplitude of a complex vector's z is what a view of its z shows; its real part isn't.
        assert_eq!(read("amplitude"), Some(Some(P::Component(Axis::Z))));
        assert_eq!(read("real"), None);
        assert_eq!(read("twice"), None);
        assert_eq!(read("loop"), None);
        assert_eq!(read("absent"), None);
    }

    /// A view of a real x is signed, so a limit on its size would hold on both sides of zero and
    /// can't be read as a limit on x. No study states one: the magnitude of one axis is taken of a
    /// complex vector alone.
    #[test]
    fn the_magnitude_of_one_axis_is_an_output_of_a_complex_vector_alone() {
        use crate::{authored_output_types, AuthoredOutputError, ProcedureStep};
        let displacement = field(ObservationQuantity::Displacement);
        let along_x = projected(P::Component(Axis::X), displacement);
        let size = [output("size", projected(P::Magnitude, along_x))];
        let real = authored_output_types(&size, &[ProcedureStep::structural_static("static")]);
        assert!(matches!(
            real,
            Err(AuthoredOutputError::MagnitudeRequiresVector)
        ));
        let harmonic = ProcedureStep::structural_harmonic("static");
        assert!(authored_output_types(&size, &[harmonic]).is_ok());
    }
}
