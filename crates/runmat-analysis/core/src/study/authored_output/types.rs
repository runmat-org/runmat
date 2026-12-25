use serde::{Deserialize, Serialize};

use crate::{
    AuthoredRegionSource, CompressionPolicy, FieldLocation, ObservationComponent,
    ObservationPurpose, ObservationQuantity, ObservationValueShape, PartialAccessPolicy, Position,
    RetentionPolicy, SamplingPolicy, SeriesWeighting, SignalPrecision,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoredOutput {
    pub output_id: String,
    pub expression: AuthoredOutputExpression,
    pub policy: AuthoredOutputPolicy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoredOutputPolicy {
    pub precision: Option<SignalPrecision>,
    pub compression: CompressionPolicy,
    pub retention: RetentionPolicy,
    pub partial_access: PartialAccessPolicy,
    pub purpose: ObservationPurpose,
}

impl Default for AuthoredOutputPolicy {
    fn default() -> Self {
        Self {
            precision: None,
            compression: CompressionPolicy::Lossless,
            retention: RetentionPolicy::Canonical,
            partial_access: PartialAccessPolicy::ManifestAndChunks,
            purpose: ObservationPurpose::Publication,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum AuthoredOutputExpression {
    AnalysisField {
        step_id: String,
        quantity: ObservationQuantity,
        location: FieldLocation,
    },
    OutputReference {
        output_id: String,
    },
    Projection {
        projection: AuthoredFieldProjection,
        source: Box<AuthoredOutputExpression>,
    },
    Recovery {
        source: Box<AuthoredOutputExpression>,
        output_location: FieldLocation,
        recovery: crate::RecoveryPolicy,
    },
    SpatialReduction {
        reduction: AuthoredSpatialReduction,
        source: Box<AuthoredOutputExpression>,
        target: AuthoredRegionSource,
        ties: AuthoredExtremaTiePolicy,
    },
    /// One analysis field reduced over two face regions into one scalar per sample:
    /// `pressure_drop(analysis, from, to)` and `transmission_loss(analysis, incident, transmitted)`.
    PortReduction {
        reduction: AuthoredPortReduction,
        source: Box<AuthoredOutputExpression>,
        first: AuthoredRegionSource,
        second: AuthoredRegionSource,
    },
    SpatialSelection {
        source: Box<AuthoredOutputExpression>,
        target: AuthoredRegionSource,
    },
    /// A per-length line parameter of an `electromagnetic line_parameters` step:
    /// `analysis.<step>.<name>.<conductor>` for a per-line value, `analysis.<step>.<name>` for a
    /// pair or matrix value.
    LineParameter {
        step_id: String,
        quantity: ObservationQuantity,
        /// The signal conductor a per-line value reads; `None` for a pair or matrix value.
        conductor: Option<String>,
        /// Number of signal conductors of the section: the extent of the matrices.
        #[serde(with = "runmat_types::wire_integer")]
        signal_conductors: usize,
    },
    Interpolation {
        source: Box<AuthoredOutputExpression>,
        positions: Vec<Position>,
    },
    Sampling {
        source: Box<AuthoredOutputExpression>,
        sampling: SamplingPolicy,
        domain: AuthoredSeriesDomain,
    },
    SeriesReduction {
        reduction: AuthoredSeriesReduction,
        source: Box<AuthoredOutputExpression>,
        domain: AuthoredSeriesDomain,
        ties: AuthoredExtremaTiePolicy,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredFieldProjection {
    Magnitude,
    Component(AuthoredVectorComponent),
    Real,
    Imaginary,
    Phase,
    /// Sound pressure level of a complex acoustic pressure, dB re 20 uPa (RMS).
    Level,
    Principal(AuthoredPrincipalSelection),
    VonMises,
}

impl AuthoredFieldProjection {
    /// The component of a vector or a tensor the projection reads. A projection of a complex
    /// value (its real part, its phase) names none.
    pub fn component(self) -> Option<ObservationComponent> {
        Some(match self {
            Self::Magnitude => ObservationComponent::Magnitude,
            Self::Component(AuthoredVectorComponent::X) => ObservationComponent::X,
            Self::Component(AuthoredVectorComponent::Y) => ObservationComponent::Y,
            Self::Component(AuthoredVectorComponent::Z) => ObservationComponent::Z,
            Self::Principal(AuthoredPrincipalSelection::Maximum) => {
                ObservationComponent::MaximumPrincipal
            }
            Self::Principal(AuthoredPrincipalSelection::Minimum) => {
                ObservationComponent::MinimumPrincipal
            }
            Self::VonMises => ObservationComponent::VonMises,
            Self::Real | Self::Imaginary | Self::Phase | Self::Level => return None,
        })
    }
}

/// The number of its field an output reads: what a limit set on the output is a limit on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssessedOutput {
    pub output_id: String,
    /// The quantity of the field it reads.
    pub quantity: ObservationQuantity,
    /// `None` when the output reads the field's stored value, with no projection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<AuthoredFieldProjection>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredPrincipalSelection {
    Maximum,
    Minimum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredVectorComponent {
    X,
    Y,
    Z,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredSpatialReduction {
    Integral,
    Mean,
    RootMeanSquare,
    EuclideanNorm,
    Minimum,
    Maximum,
    Resultant,
    Moment {
        about: Position,
    },
    /// ∫ v·n dA of a vector field through a face region.
    NormalFlux,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredPortReduction {
    /// Area-weighted mean over the first region minus that over the second (pressure drop).
    MeanDifference,
    /// 10·log10 of the incident port power over the transmitted port power, dB.
    TransmissionLoss,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredExtremaTiePolicy {
    FirstCanonical,
    AllLocations,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredSeriesDomain {
    Time,
    Frequency,
    LoadFactor,
    StudyParameter { input_id: String },
    Mode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredSeriesReduction {
    Minimum,
    Maximum,
    AbsoluteMaximum,
    Mean { weighting: SeriesWeighting },
    RootMeanSquare { weighting: SeriesWeighting },
    Variance { weighting: SeriesWeighting },
    Envelope,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum AuthoredOutputType {
    Field {
        value: AuthoredOutputValue,
        shape: ObservationValueShape,
        domain: AuthoredFieldDomain,
        location: FieldLocation,
    },
    SpatialExtremum {
        value: AuthoredOutputValue,
    },
    Reduced {
        value: AuthoredOutputValue,
        shape: ObservationValueShape,
    },
    /// A field sampled at `points` positions: one for a point, more along a path.
    Probe {
        value: AuthoredOutputValue,
        shape: ObservationValueShape,
        domain: AuthoredFieldDomain,
        points: usize,
    },
    History {
        sample: Box<AuthoredOutputType>,
        domain: AuthoredSeriesDomain,
    },
    SeriesExtremum {
        value: AuthoredOutputValue,
    },
    Envelope {
        value: AuthoredOutputValue,
        shape: ObservationValueShape,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredOutputValue {
    Physical(ObservationQuantity),
    Derived(runmat_types::physical::DynamicDimension),
    /// `norm` over a region, the square root of ∫ |f|² over it: `source` times the square root
    /// of `measure`, the region's length, area or volume.
    RegionNorm {
        source: runmat_types::physical::DynamicDimension,
        measure: runmat_types::PhysicalDimension,
    },
    Dimensionless,
}

impl AuthoredOutputValue {
    /// The dimension of the value. `None` when it is not a product of whole powers of the base
    /// dimensions, as for a norm over a volume, or when the quantity has none.
    pub fn descriptor(self) -> Option<runmat_types::physical::DynamicDimension> {
        match self {
            Self::Physical(quantity) => quantity.quantity_descriptor(),
            Self::Derived(dimension) => Some(dimension),
            Self::RegionNorm { source, measure } => (measure.length % 2 == 0)
                .then(|| runmat_types::PhysicalDimension::LENGTH.power(measure.length / 2))
                .flatten()
                .and_then(|root| source.multiply(root.into())),
            Self::Dimensionless => Some(runmat_types::PhysicalDimension::DIMENSIONLESS.into()),
        }
    }

    /// The dimension of the value's square, which is whole for every value.
    pub(super) fn squared_descriptor(self) -> Option<runmat_types::physical::DynamicDimension> {
        match self {
            Self::RegionNorm { source, measure } => source.power(2)?.multiply(measure.into()),
            value => value.descriptor()?.power(2),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredFieldDomain {
    Real,
    Complex,
    Statistical,
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::PhysicalDimension;

    #[test]
    fn a_norm_over_a_volume_has_no_whole_dimension_and_its_square_has_one() {
        let norm = |measure| AuthoredOutputValue::RegionNorm {
            source: PhysicalDimension::LENGTH.into(),
            measure,
        };
        assert_eq!(norm(PhysicalDimension::VOLUME).descriptor(), None);
        assert_eq!(
            norm(PhysicalDimension::VOLUME).squared_descriptor(),
            Some(PhysicalDimension::LENGTH.power(5).unwrap().into())
        );
        assert_eq!(
            norm(PhysicalDimension::AREA).descriptor(),
            Some(PhysicalDimension::AREA.into())
        );
    }
}
