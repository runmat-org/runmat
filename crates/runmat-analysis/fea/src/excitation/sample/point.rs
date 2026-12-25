use crate::excitation::ProjectionSample;

use super::{ExcitationSamplePoint, MISSING_ENDPOINT_LIMIT};
use runmat_analysis_core::{SignalSampleApproach, TabulatedSignal};

impl From<ExcitationSamplePoint<'_>> for ProjectionSample {
    fn from(sample: ExcitationSamplePoint<'_>) -> Self {
        match sample {
            ExcitationSamplePoint::Static => Self::Static,
            ExcitationSamplePoint::TimeSeconds { value, approach } => {
                Self::TimeSeconds { value, approach }
            }
            ExcitationSamplePoint::FrequencyHertz { value, approach } => {
                Self::FrequencyHertz { value, approach }
            }
            ExcitationSamplePoint::StudyParameter {
                parameter_id,
                canonical_value,
                approach,
            } => Self::StudyParameter {
                parameter_id: parameter_id.to_string(),
                canonical_value,
                approach,
            },
        }
    }
}

impl<'a> TryFrom<&'a ProjectionSample> for ExcitationSamplePoint<'a> {
    type Error = super::super::RealizationError;
    fn try_from(sample: &'a ProjectionSample) -> Result<Self, Self::Error> {
        let invalid = || Self::Error::new("invalid canonical excitation sample point");
        Ok(match sample {
            ProjectionSample::Static => Self::Static,
            ProjectionSample::TimeSeconds { value, approach }
                if value.is_finite() && !(*value == 0.0 && value.is_sign_negative()) =>
            {
                Self::TimeSeconds {
                    value: *value,
                    approach: *approach,
                }
            }
            ProjectionSample::FrequencyHertz { value, approach }
                if value.is_finite()
                    && *value >= 0.0
                    && !(*value == 0.0 && value.is_sign_negative()) =>
            {
                Self::FrequencyHertz {
                    value: *value,
                    approach: *approach,
                }
            }
            ProjectionSample::StudyParameter {
                parameter_id,
                canonical_value,
                approach,
            } if !parameter_id.trim().is_empty() && canonical_value.is_finite() => {
                Self::StudyParameter {
                    parameter_id,
                    canonical_value: *canonical_value,
                    approach: *approach,
                }
            }
            _ => return Err(invalid()),
        })
    }
}

/// Resolve an authored initial signal sample without inventing a separate domain law.
pub(crate) fn initial_signal_sample_point<Q>(
    representation: &runmat_analysis_core::SignalRepresentation<Q>,
    abscissa: f64,
    approach: SignalSampleApproach,
) -> Result<ExcitationSamplePoint<'_>, super::super::RealizationError> {
    use runmat_analysis_core::{SignalRepresentation, TabulatedSignalDomain};
    if !abscissa.is_finite() {
        return Err(super::super::RealizationError::new(
            "invalid initial sample coordinate",
        ));
    }
    match representation {
        SignalRepresentation::Tabulated(table) => {
            require_authored_limit(table, abscissa, approach)?;
            match &table.domain {
                TabulatedSignalDomain::StudyParameter { parameter_id, .. }
                    if !parameter_id.trim().is_empty() =>
                {
                    Ok(ExcitationSamplePoint::StudyParameter {
                        parameter_id,
                        canonical_value: abscissa,
                        approach,
                    })
                }
                TabulatedSignalDomain::TimeSeconds
                    if !(abscissa == 0. && abscissa.is_sign_negative()) =>
                {
                    Ok(ExcitationSamplePoint::TimeSeconds {
                        value: abscissa,
                        approach,
                    })
                }
                _ => Err(super::super::RealizationError::new(
                    "incompatible initial signal domain",
                )),
            }
        }
        _ if !(abscissa == 0. && abscissa.is_sign_negative()) => {
            Ok(ExcitationSamplePoint::TimeSeconds {
                value: abscissa,
                approach,
            })
        }
        _ => Err(super::super::RealizationError::new(
            "invalid initial time coordinate",
        )),
    }
}

/// An authored one-sided sample names a knot that has a value on that side. A time schedule's
/// own one-sided samples need no such knot: they ask every signal for its limit there.
fn require_authored_limit<Q>(
    table: &TabulatedSignal<Q>,
    abscissa: f64,
    approach: SignalSampleApproach,
) -> Result<(), super::super::RealizationError> {
    let (Some(first), Some(last)) = (table.knots.first(), table.knots.last()) else {
        return Ok(());
    };
    let refused = |message| Err(super::super::RealizationError::new(message));
    let missing_end = match approach {
        SignalSampleApproach::At => return Ok(()),
        SignalSampleApproach::LeftLimit => first.abscissa,
        SignalSampleApproach::RightLimit => last.abscissa,
    };
    if abscissa < first.abscissa || abscissa > last.abscissa {
        // Outside the table the extrapolation policy decides, as for an ordinary sample.
        Ok(())
    } else if table.knots.iter().all(|knot| knot.abscissa != abscissa) {
        refused("one-sided signal sampling requires an exact knot abscissa")
    } else if abscissa == missing_end {
        refused(MISSING_ENDPOINT_LIMIT)
    } else {
        Ok(())
    }
}
