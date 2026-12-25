//! Engineering acceptance over explicit scalar outputs and per-mode lists (one real value per
//! mode of a modal step, every mode held to the bounds). Independent of solver placement.
use super::{AuthoredOutputType, AuthoredOutputValue};
use runmat_types::physical::{unit_kind, unit_times_half_length_powers, DynamicDimension};
use runmat_types::PhysicalDimension;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod point;
pub(super) use point::validate_point_assessments;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssessmentStatus {
    Passed,
    Failed,
    Indeterminate,
}

/// Stable API alias of the shared checked quantity representation. SI dimensions,
/// nominal angle powers and known semantic roles travel together.
pub type AssessmentQuantity = runmat_types::physical::DimensionedScalar;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum AssessmentRule {
    Function {
        function: AssessmentFunctionReference,
        parameters: Vec<AssessmentQuantity>,
    },
    Maximum {
        bound: AssessmentQuantity,
    },
    Minimum {
        bound: AssessmentQuantity,
    },
    Range {
        minimum: AssessmentQuantity,
        maximum: AssessmentQuantity,
    },
}

/// A checked named function revision, resolved by the ordinary project module graph.
/// The output value and parameters cross the numerical boundary in canonical SI units.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentFunctionReference {
    pub module_path: String,
    pub symbol: String,
    pub source_digest: [u8; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentFunctionOutcome {
    pub evaluated: bool,
    pub accepted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssessmentFunctionEvaluation {
    NotExecuted,
    Failed,
    Completed(AssessmentFunctionOutcome),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssessmentEvidenceRequirement {
    /// Compare the declared output at its authored sample coordinates; no continuum certification.
    AuthoredSamples,
    /// A certified error bound must establish the comparison, including between samples.
    CertifiedBound,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoredAssessment {
    pub assessment_id: String,
    pub output_id: String,
    pub rule: AssessmentRule,
    pub evidence: AssessmentEvidenceRequirement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssessmentIssue {
    InvalidDefinition,
    MissingOutput,
    IncompleteOutput,
    NonfiniteValue,
    DimensionMismatch,
    NumericalEvidenceUnavailable,
    CertifiedBoundUnavailable,
    ComparisonUncertain,
    Cancelled,
    ResourceLimit,
    FunctionFailed,
    FunctionExecutionUnavailable,
    FunctionEvidenceUnavailable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessmentResult {
    pub assessment_id: String,
    pub output_id: String,
    pub status: AssessmentStatus,
    pub measured: Option<AssessmentQuantity>,
    pub issue: Option<AssessmentIssue>,
}

#[derive(Debug, Clone, Copy)]
pub struct AssessmentMeasurement {
    /// The value in canonical SI units.
    pub value: f64,
    /// Its dimension. `None` for a value no unit of whole powers measures, such as a norm over a
    /// volume; only a function can assess that.
    pub dimension: Option<DynamicDimension>,
    pub complete: bool,
    pub numerically_acceptable: bool,
    /// Absolute error bound in the same canonical units; absence is not zero error.
    pub absolute_error_bound: Option<f64>,
}

impl AssessmentMeasurement {
    fn quantity(&self) -> Option<AssessmentQuantity> {
        AssessmentQuantity::try_from_descriptor(self.dimension?, self.value).ok()
    }
}

impl AssessmentRule {
    pub fn bounds(&self) -> (Option<AssessmentQuantity>, Option<AssessmentQuantity>) {
        match *self {
            Self::Function { .. } => (None, None),
            Self::Maximum { bound } => (None, Some(bound)),
            Self::Minimum { bound } => (Some(bound), None),
            Self::Range { minimum, maximum } => (Some(minimum), Some(maximum)),
        }
    }
}

/// Check the assessments of a study that is about to be checked, solved or assessed: their form
/// ([`validate_assessment_form`]) and that every bound has the unit of the output it limits.
pub fn validate_assessments(
    assessments: &[AuthoredAssessment],
    outputs: &BTreeMap<String, AuthoredOutputType>,
) -> Result<(), String> {
    validate_assessment_form(assessments, outputs)?;
    for assessment in assessments {
        let Some(value) = assessed_value(outputs.get(&assessment.output_id)) else {
            continue;
        };
        let (minimum, maximum) = assessment.rule.bounds();
        for bound in [minimum, maximum].into_iter().flatten() {
            if !value
                .descriptor()
                .is_some_and(|dimension| bound.descriptor().is_compatible_with(dimension))
            {
                return Err(unfit_bound(assessment, value, bound.descriptor()));
            }
        }
    }
    Ok(())
}

/// Why a bound does not fit its output, with the unit the output is in.
fn unfit_bound(
    assessment: &AuthoredAssessment,
    value: AuthoredOutputValue,
    bound: DynamicDimension,
) -> String {
    let si_unit = |dimension: DynamicDimension| {
        unit_kind(dimension.dimension(), dimension.angle_power()).map(|row| row.si_example)
    };
    let unit = match value {
        AuthoredOutputValue::RegionNorm { source, measure } => {
            si_unit(source).map(|unit| unit_times_half_length_powers(unit, measure.length))
        }
        value => value
            .descriptor()
            .map(|dimension| match si_unit(dimension) {
                Some(unit) => unit.to_string(),
                None => base_units(dimension),
            }),
    };
    let output = &assessment.output_id;
    let limit = if bound.is_dimensionless() {
        "without a unit".to_string()
    } else {
        match unit_kind(bound.dimension(), bound.angle_power()) {
            // The same unit for another quantity, such as an energy and a moment.
            Some(row) if value.descriptor().map(|own| own.dimension()) == Some(row.dimension) => {
                "that measures another quantity".to_string()
            }
            Some(row) => format!("in {} ({})", row.si_example, row.kind),
            None => format!("in {}", base_units(bound)),
        }
    };
    let mut message = match unit.as_deref() {
        Some("1") => format!(
            "assessment `{}`: output `{output}` has no unit, so it can't be compared with a limit \
             {limit}",
            assessment.assessment_id
        ),
        Some(unit) => format!(
            "assessment `{}`: output `{output}` is in {unit}, so it can't be compared with a \
             limit {limit}",
            assessment.assessment_id
        ),
        None => format!(
            "assessment `{}`: output `{output}` can't be compared with a limit {limit}",
            assessment.assessment_id
        ),
    };
    if matches!(value, AuthoredOutputValue::RegionNorm { .. }) {
        message.push_str(
            ". `norm` adds up over the region, so its value grows with the region's size. Use \
             `rms` for a typical value, or `max` for the largest. If an earlier version reported \
             passed or failed for this limit, that verdict doesn't mean anything",
        );
    }
    message
}

/// A dimension the kind table does not name, in SI base units (`kg*m^3/s^2`).
fn base_units(dimension: DynamicDimension) -> String {
    let base = dimension.dimension();
    let powers = [
        ("kg", base.mass),
        ("m", base.length),
        ("A", base.current),
        ("K", base.temperature),
        ("mol", base.amount),
        ("cd", base.luminous_intensity),
        ("bit", base.information),
        ("rad", dimension.angle_power()),
        ("s", base.time),
    ];
    let factor = |(unit, power): (&str, i8)| match power.unsigned_abs() {
        1 => unit.to_string(),
        power => format!("{unit}^{power}"),
    };
    let above = powers.iter().filter(|(_, power)| *power > 0);
    let below = powers.iter().filter(|(_, power)| *power < 0);
    let mut text = above.map(|p| factor(*p)).collect::<Vec<_>>().join("*");
    if text.is_empty() {
        text.push('1');
    }
    for power in below {
        text.push('/');
        text.push_str(&factor(*power));
    }
    text
}

/// Check the form of a study's assessments without comparing units. A saved study is read with
/// this check alone: earlier versions accepted a limit on `norm` in the unit of its field, and
/// such a result still opens.
pub fn validate_assessment_form(
    assessments: &[AuthoredAssessment],
    outputs: &BTreeMap<String, AuthoredOutputType>,
) -> Result<(), String> {
    let mut ids = BTreeSet::new();
    for assessment in assessments {
        if assessment.assessment_id.trim().is_empty() || !ids.insert(&assessment.assessment_id) {
            return Err("assessment ids must be nonempty and unique".into());
        }
        let output = outputs.get(&assessment.output_id);
        assessed_value(output).ok_or_else(|| {
            let mut message = format!(
                "assessment `{}` requires a declared real scalar output",
                assessment.assessment_id
            );
            if let Some(reason) = output.and_then(|output| not_one_real_number(assessment, output))
            {
                message.push_str(&format!("; `{}` {reason}", assessment.output_id));
            }
            message
        })?;
        if let AssessmentRule::Function {
            function,
            parameters,
        } = &assessment.rule
        {
            if assessment_output_is_per_mode(outputs.get(&assessment.output_id)) {
                return Err(format!(
                    "assessment `{}` applies a function to a per-mode output; a function assessment requires a scalar output",
                    assessment.assessment_id
                ));
            }
            if function.module_path.trim().is_empty()
                || function.symbol.trim().is_empty()
                || function.source_digest == [0; 32]
                || parameters.iter().any(|p| !p.canonical_value().is_finite())
            {
                return Err(format!(
                    "assessment `{}` has an invalid function revision or parameters",
                    assessment.assessment_id
                ));
            }
        }
        let (minimum, maximum) = assessment.rule.bounds();
        for bound in [minimum, maximum].into_iter().flatten() {
            if !bound.canonical_value().is_finite() {
                return Err(format!(
                    "assessment `{}` has a bound that is not finite",
                    assessment.assessment_id
                ));
            }
        }
        if minimum
            .zip(maximum)
            .is_some_and(|(a, b)| a.canonical_value() > b.canonical_value())
        {
            return Err("assessment minimum exceeds maximum".into());
        }
    }
    Ok(())
}

pub fn assessment_output_dimension(
    output: Option<&AuthoredOutputType>,
) -> Option<PhysicalDimension> {
    Some(assessment_output_descriptor(output)?.dimension())
}

/// Whether `output` is a per-mode list: a real scalar field at the `mode` location, one value per
/// mode of a `modal` or `prestressed_modal` step. An assessment on it holds every mode to its
/// bounds and reports the governing mode.
pub fn assessment_output_is_per_mode(output: Option<&AuthoredOutputType>) -> bool {
    matches!(
        output,
        Some(AuthoredOutputType::Field {
            shape: crate::ObservationValueShape::Scalar,
            location: crate::FieldLocation::Mode,
            ..
        })
    )
}

/// Why an output is not one real number per run, and the form that is.
fn not_one_real_number(
    assessment: &AuthoredAssessment,
    output: &AuthoredOutputType,
) -> Option<String> {
    use crate::{
        AuthoredFieldDomain as Domain, AuthoredSeriesDomain, ObservationValueShape as Shape,
    };
    Some(match output {
        AuthoredOutputType::Probe { points, .. } if *points != 1 => {
            format!("samples {points} points along a path, so assess one point at a time")
        }
        AuthoredOutputType::Probe {
            domain: Domain::Complex,
            ..
        }
        | AuthoredOutputType::Field {
            domain: Domain::Complex,
            ..
        } => "is complex, so assess its amplitude".into(),
        AuthoredOutputType::Probe { shape, .. }
        | AuthoredOutputType::Reduced { shape, .. }
        | AuthoredOutputType::Envelope { shape, .. }
            if *shape != Shape::Scalar =>
        {
            "has several components, so assess one component or the magnitude".into()
        }
        AuthoredOutputType::Field { .. } | AuthoredOutputType::Envelope { .. } => {
            "is a whole field, so assess its maximum over a region or its value at a point".into()
        }
        AuthoredOutputType::History { domain, .. } => {
            let (one, series) = match domain {
                AuthoredSeriesDomain::Time => ("time", "time".into()),
                AuthoredSeriesDomain::Frequency => ("frequency", "frequency".into()),
                AuthoredSeriesDomain::LoadFactor => ("load factor", "load_factor".into()),
                AuthoredSeriesDomain::Mode => ("mode", "mode".into()),
                AuthoredSeriesDomain::StudyParameter { input_id } => {
                    (input_id.as_str(), format!("input.{input_id}"))
                }
            };
            let limit = point::limit_on_samples(&assessment.rule, &assessment.output_id, &series);
            format!("has one value per {one}, so {limit}")
        }
        _ => return None,
    })
}

/// The dimension of an output an assessment can hold to bounds. `None` for an output an
/// assessment cannot read, and for one whose unit is not a product of whole powers.
pub fn assessment_output_descriptor(
    output: Option<&AuthoredOutputType>,
) -> Option<DynamicDimension> {
    assessed_value(output)?.descriptor()
}

/// What an assessment reads: one real number per run (a peak, a reduction, a value sampled at
/// one point), or one per mode.
fn assessed_value(output: Option<&AuthoredOutputType>) -> Option<AuthoredOutputValue> {
    Some(match output? {
        AuthoredOutputType::SpatialExtremum { value }
        | AuthoredOutputType::SeriesExtremum { value }
        | AuthoredOutputType::Reduced {
            value,
            shape: crate::ObservationValueShape::Scalar,
        }
        | AuthoredOutputType::Probe {
            value,
            shape: crate::ObservationValueShape::Scalar,
            domain: crate::AuthoredFieldDomain::Real | crate::AuthoredFieldDomain::Statistical,
            points: 1,
        }
        | AuthoredOutputType::Field {
            value,
            shape: crate::ObservationValueShape::Scalar,
            location: crate::FieldLocation::Mode,
            ..
        } => *value,
        _ => return None,
    })
}

pub fn evaluate_assessment(
    assessment: &AuthoredAssessment,
    measurement: Option<AssessmentMeasurement>,
) -> AssessmentResult {
    evaluate_with_outcome(
        assessment,
        measurement,
        AssessmentFunctionEvaluation::NotExecuted,
    )
}

fn evaluate_with_outcome(
    assessment: &AuthoredAssessment,
    measurement: Option<AssessmentMeasurement>,
    outcome: AssessmentFunctionEvaluation,
) -> AssessmentResult {
    let mut result = AssessmentResult {
        assessment_id: assessment.assessment_id.clone(),
        output_id: assessment.output_id.clone(),
        status: AssessmentStatus::Indeterminate,
        measured: measurement.and_then(|value| value.quantity()),
        issue: None,
    };
    let Some(measurement) = measurement else {
        result.issue = Some(AssessmentIssue::MissingOutput);
        return result;
    };
    let (minimum, maximum) = assessment.rule.bounds();
    if minimum
        .zip(maximum)
        .is_some_and(|(a, b)| a.canonical_value() > b.canonical_value())
    {
        result.issue = Some(AssessmentIssue::InvalidDefinition);
        return result;
    }
    let issue = if !measurement.complete {
        Some(AssessmentIssue::IncompleteOutput)
    } else if !measurement.value.is_finite()
        || [minimum, maximum]
            .into_iter()
            .flatten()
            .any(|b| !b.canonical_value().is_finite())
    {
        Some(AssessmentIssue::NonfiniteValue)
    } else if [minimum, maximum].into_iter().flatten().any(|b| {
        !measurement
            .dimension
            .is_some_and(|dimension| b.descriptor().is_compatible_with(dimension))
    }) {
        Some(AssessmentIssue::DimensionMismatch)
    } else if !measurement.numerically_acceptable {
        Some(AssessmentIssue::NumericalEvidenceUnavailable)
    } else {
        None
    };
    if let Some(issue) = issue {
        result.issue = Some(issue);
        return result;
    }
    // Imported functions must go through callable admission and bounded execution. They must
    // never fall through to a comparison with no bounds and accidentally report success.
    if matches!(assessment.rule, AssessmentRule::Function { .. }) {
        if assessment.evidence == AssessmentEvidenceRequirement::CertifiedBound {
            result.issue = Some(AssessmentIssue::CertifiedBoundUnavailable);
        } else {
            match outcome {
                AssessmentFunctionEvaluation::Completed(outcome) if outcome.evaluated => {
                    result.status = if outcome.accepted {
                        AssessmentStatus::Passed
                    } else {
                        AssessmentStatus::Failed
                    };
                }
                AssessmentFunctionEvaluation::Completed(_) => {
                    result.issue = Some(AssessmentIssue::FunctionEvidenceUnavailable)
                }
                AssessmentFunctionEvaluation::Failed => {
                    result.issue = Some(AssessmentIssue::FunctionFailed)
                }
                AssessmentFunctionEvaluation::NotExecuted => {
                    result.issue = Some(AssessmentIssue::FunctionExecutionUnavailable)
                }
            }
        }
        return result;
    }
    let error = match assessment.evidence {
        AssessmentEvidenceRequirement::AuthoredSamples => 0.0,
        AssessmentEvidenceRequirement::CertifiedBound => match measurement.absolute_error_bound {
            Some(error) if error.is_finite() && error >= 0.0 => error,
            _ => {
                result.issue = Some(AssessmentIssue::CertifiedBoundUnavailable);
                return result;
            }
        },
    };
    let low = measurement.value - error;
    let high = measurement.value + error;
    if !low.is_finite() || !high.is_finite() {
        result.issue = Some(AssessmentIssue::ComparisonUncertain);
        return result;
    }
    let passed = minimum.is_none_or(|b| low >= b.canonical_value())
        && maximum.is_none_or(|b| high <= b.canonical_value());
    let failed = minimum.is_some_and(|b| high < b.canonical_value())
        || maximum.is_some_and(|b| low > b.canonical_value());
    result.status = if passed {
        AssessmentStatus::Passed
    } else if failed {
        AssessmentStatus::Failed
    } else {
        AssessmentStatus::Indeterminate
    };
    if !passed && !failed {
        result.issue = Some(AssessmentIssue::ComparisonUncertain);
    }
    result
}

/// Evaluate an assessment on a per-mode output: each mode's value against the bounds. Any failed
/// mode fails the assessment, and the most violating mode governs. Otherwise any indeterminate
/// mode makes the result indeterminate. When every mode passes, the mode closest to a bound
/// governs. Returns the governing mode's result and its zero-based index (`None` with no modes).
pub fn evaluate_per_mode_assessment(
    assessment: &AuthoredAssessment,
    measurements: &[AssessmentMeasurement],
) -> (AssessmentResult, Option<usize>) {
    if matches!(assessment.rule, AssessmentRule::Function { .. }) {
        let mut result = evaluate_assessment(assessment, None);
        result.issue = Some(AssessmentIssue::InvalidDefinition);
        return (result, None);
    }
    if measurements.is_empty() {
        return (evaluate_assessment(assessment, None), None);
    }
    let (minimum, maximum) = assessment.rule.bounds();
    // Signed distance inside the bounds, in canonical units; negative outside.
    let margin = |measurement: &AssessmentMeasurement| {
        let value = measurement.value;
        [
            minimum.map(|bound| value - bound.canonical_value()),
            maximum.map(|bound| bound.canonical_value() - value),
        ]
        .into_iter()
        .flatten()
        .fold(f64::INFINITY, f64::min)
    };
    let results = measurements
        .iter()
        .map(|measurement| evaluate_assessment(assessment, Some(*measurement)))
        .collect::<Vec<_>>();
    let governing = |status: AssessmentStatus| {
        results
            .iter()
            .enumerate()
            .filter(|(_, result)| result.status == status)
            .min_by(|(a, _), (b, _)| {
                margin(&measurements[*a]).total_cmp(&margin(&measurements[*b]))
            })
            .map(|(index, _)| index)
    };
    let index = governing(AssessmentStatus::Failed)
        .or_else(|| {
            results
                .iter()
                .position(|result| result.status == AssessmentStatus::Indeterminate)
        })
        .or_else(|| governing(AssessmentStatus::Passed))
        .unwrap_or(0);
    (results[index].clone(), Some(index))
}

pub fn evaluate_function_assessment(
    assessment: &AuthoredAssessment,
    measurement: Option<AssessmentMeasurement>,
    outcome: AssessmentFunctionEvaluation,
) -> AssessmentResult {
    let mut result = evaluate_with_outcome(assessment, measurement, outcome);
    if !matches!(assessment.rule, AssessmentRule::Function { .. }) {
        result.issue = Some(AssessmentIssue::InvalidDefinition);
        result.status = AssessmentStatus::Indeterminate;
        return result;
    }
    result
}

#[cfg(test)]
mod tests;
