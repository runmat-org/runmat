//! States which part a point output was read from when the point lies on the border of parts.
//!
//! An element field (stress, strain) has one value per element, so it jumps where two materials
//! meet. A point on that border touches elements of both parts, and the output reads the one with
//! the lowest stable identity: which part that is depends on the mesh. The warning names it. It
//! never changes a value, a status or a verdict.
use std::collections::BTreeSet;

use runmat_analysis_core::{AnalysisModel, ObservationId, ObservationTarget, PropertyRegionScope};

use crate::{
    diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity},
    physics::thermal::joint_side::body_name,
    results::field::{
        RecoveredFieldCatalog, RecoveredFieldDefinition, RecoveredFieldEntityDomain,
        RecoveredFieldSample,
    },
    topology::ProjectedElement,
};

use super::{
    contract::{
        ObservationError, ResolvedObservation, ResolvedObservationPlan, ResolvedObservationTarget,
    },
    distributed_numeric::project_observation_value,
    history::{SeriesReductionPayload, SeriesReductionResult},
    topology::ObservationTopology,
};

/// Code of the warning that a point output lies on the border of parts with different values.
pub const POINT_ON_PART_BORDER_CODE: &str = "FEA_POINT_ON_PART_BORDER";

/// Smallest difference between two parts that is stated, as a share of the larger value.
///
/// It lies above what a mesh alone does to the closest elements of two bonded parts where the
/// exact value has no jump: up to 1.5 % for the von Mises stress of one material on both sides.
/// Copper on steel, stretched along the border, differs by a third and more.
const DIFFERENCE: f64 = 0.02;

/// Values below this share of the field's largest magnitude are solver rounding: they count as
/// zero, so two parts without load do not differ.
const ROUNDING: f64 = 1.0e-9;

/// The point outputs of one plan that touch several parts.
#[derive(Default)]
pub(crate) struct BorderPoints {
    outputs: Vec<BorderOutput>,
}

struct BorderOutput {
    observation: ResolvedObservation,
    /// The part the output is read from, then the other parts at the point by name.
    parts: Vec<TouchingPart>,
    samples: Vec<Sample>,
}

/// Bodies the study gives one name and one material are one part.
struct TouchingPart {
    name: String,
    material: Option<String>,
    /// Where the source field stores the part's elements at the point.
    positions: Vec<usize>,
}

struct Sample {
    coordinate: RecoveredFieldSample,
    /// The magnitude a difference is measured against.
    scale: f64,
    /// How far each other part is from the part read.
    distances: Vec<f64>,
}

impl BorderPoints {
    /// Searches the mesh once per point output of an element field; a mesh of one part and a plan
    /// without such an output need no search.
    pub(crate) fn find<'f>(
        plan: &ResolvedObservationPlan,
        model: &AnalysisModel,
        topology: &ObservationTopology,
        definitions: impl IntoIterator<Item = &'f RecoveredFieldDefinition> + Clone,
    ) -> Result<Self, ObservationError> {
        let Some(projection) = topology.solid_projection.as_deref() else {
            return Ok(Self::default());
        };
        let mut several_parts = None;
        let mut outputs = Vec::new();
        for observation in &plan.observations {
            let (
                ObservationTarget::Point { position },
                ResolvedObservationTarget::Elements {
                    domain: RecoveredFieldEntityDomain::VolumeElements,
                    indices,
                    ..
                },
            ) = (&observation.spec.target, &observation.target)
            else {
                continue;
            };
            let ([read], Some(definition)) = (
                indices.as_slice(),
                definitions.clone().into_iter().find(|definition| {
                    definition.identity() == observation.source_field_definition_identity
                }),
            ) else {
                continue;
            };
            if !*several_parts.get_or_insert_with(|| {
                projection
                    .elements
                    .windows(2)
                    .any(|pair| pair[0].region_id != pair[1].region_id)
            }) {
                break;
            }
            let touching = projection
                .volume_elements_at(position.canonical_value())
                .map_err(|error| ObservationError::Invalid(error.to_string()))?;
            let stored = topology
                .stored_positions(definition)
                .map_err(|error| ObservationError::Invalid(error.to_string()))?;
            let mut parts = vec![TouchingPart::of(model, &projection.elements[*read])];
            for element in touching {
                let Some(position) = stored.position(element) else {
                    continue;
                };
                let part = TouchingPart::of(model, &projection.elements[element]);
                let index = parts
                    .iter()
                    .position(|known| known.name == part.name && known.material == part.material)
                    .unwrap_or_else(|| {
                        parts.push(part);
                        parts.len() - 1
                    });
                parts[index].positions.push(position);
            }
            parts[1..].sort_by(|left, right| left.name.cmp(&right.name));
            if parts.len() > 1 {
                outputs.push(BorderOutput {
                    observation: observation.clone(),
                    parts,
                    samples: Vec::new(),
                });
            }
        }
        Ok(Self { outputs })
    }

    /// Records how far the parts are apart in the field that `output` reads at `coordinate`.
    pub(crate) fn compare(
        &mut self,
        output: &ObservationId,
        fields: &RecoveredFieldCatalog,
        coordinate: RecoveredFieldSample,
    ) {
        for border in &mut self.outputs {
            if &border.observation.spec.observation_id == output {
                border.compare(fields, coordinate);
            }
        }
    }

    /// The same for outputs of a plan evaluated on one state, whatever sample its fields carry.
    pub(crate) fn compare_state(&mut self, fields: &RecoveredFieldCatalog) {
        for border in &mut self.outputs {
            let source = border.observation.source_field_definition_identity;
            for field in fields.fields() {
                if field.definition().identity() == source {
                    border.compare(fields, field.sample());
                }
            }
        }
    }

    /// One warning per output whose parts differ where its value comes from: at the samples that
    /// gave a smallest or largest value over a series, otherwise at any sample the output holds.
    pub(crate) fn diagnostics(self, reductions: &[SeriesReductionResult]) -> Vec<FeaDiagnostic> {
        self.outputs
            .iter()
            .filter_map(|border| {
                let judged = reductions
                    .iter()
                    .find(|reduction| {
                        reduction.observation_id == border.observation.spec.observation_id
                    })
                    .map(extremum_samples)
                    .unwrap_or_default();
                border.diagnostic(&judged)
            })
            .collect()
    }
}

/// The samples that gave a smallest or largest value; empty when every sample contributes.
fn extremum_samples(reduction: &SeriesReductionResult) -> Vec<RecoveredFieldSample> {
    let extrema: Vec<_> = match &reduction.payload {
        SeriesReductionPayload::Values { extrema, .. } => extrema.iter().collect(),
        SeriesReductionPayload::Envelope { minima, maxima, .. } => {
            minima.iter().chain(maxima).collect()
        }
    };
    extrema
        .into_iter()
        .map(|extremum| extremum.source.coordinate)
        .collect()
}

impl TouchingPart {
    fn of(model: &AnalysisModel, element: &ProjectedElement) -> Self {
        let selects = |scope: &PropertyRegionScope| match scope {
            PropertyRegionScope::All => true,
            PropertyRegionScope::Region(selection) => std::iter::once(&element.region_id)
                .chain(&element.provenance)
                .any(|entity| selection.matches_persistent_entity(entity)),
        };
        Self {
            name: body_name(model, &element.region_id, &element.provenance),
            material: model
                .material_assignments
                .iter()
                .find(|assignment| selects(assignment.target.scope()))
                .map(|assignment| assignment.assigned_material_id.clone()),
            positions: Vec::new(),
        }
    }
}

impl BorderOutput {
    fn compare(&mut self, fields: &RecoveredFieldCatalog, coordinate: RecoveredFieldSample) {
        let Some(field) = fields.get(
            self.observation.source_field_definition_identity,
            coordinate,
        ) else {
            return;
        };
        let (Ok(width), Some(stored)) = (
            field.definition().storage_component_count(),
            field.storage().as_host_f64(),
        ) else {
            return;
        };
        // Compared as the output reads them, for example as von Mises stress.
        let values = |part: &TouchingPart| {
            part.positions
                .iter()
                .filter_map(|position| {
                    let value = stored.get(position * width..(position + 1) * width)?;
                    project_observation_value(field.definition(), value, &self.observation).ok()
                })
                .collect::<Vec<_>>()
        };
        let parts = self.parts.iter().map(values).collect::<Vec<_>>();
        let peak = stored
            .iter()
            .fold(0.0_f64, |peak, value| peak.max(value.abs()));
        let mut sample = measure(coordinate, &parts);
        sample.scale = sample.scale.max(ROUNDING / DIFFERENCE * peak);
        self.samples.push(sample);
    }

    fn diagnostic(&self, judged: &[RecoveredFieldSample]) -> Option<FeaDiagnostic> {
        let differing = differing_parts(&self.samples, judged);
        let [read, others @ ..] = self.parts.as_slice() else {
            return None;
        };
        let others = others
            .iter()
            .enumerate()
            .filter(|(index, _)| differing.contains(index))
            .map(|(_, part)| part.name.as_str())
            .collect::<Vec<_>>();
        (!others.is_empty()).then(|| FeaDiagnostic {
            code: POINT_ON_PART_BORDER_CODE.into(),
            severity: FeaDiagnosticSeverity::Warning,
            message: message(&self.observation.spec.observation_id.0, &read.name, &others),
        })
    }
}

/// The other parts, by index, whose value differs from the part read at a judged sample. Without
/// judged samples every sample counts, each against the largest of them, so a state near zero in
/// a series is no difference.
fn differing_parts(samples: &[Sample], judged: &[RecoveredFieldSample]) -> BTreeSet<usize> {
    let samples = samples
        .iter()
        .filter(|sample| judged.is_empty() || judged.contains(&sample.coordinate))
        .collect::<Vec<_>>();
    let scale = samples
        .iter()
        .map(|sample| sample.scale)
        .fold(0.0, f64::max);
    samples
        .iter()
        .flat_map(|sample| sample.distances.iter().enumerate())
        .filter(|(_, distance)| **distance > DIFFERENCE * scale)
        .map(|(index, _)| index)
        .collect()
}

/// Bodies of one name but different materials cannot be told apart by it, so the text says so.
fn message(output: &str, read: &str, others: &[&str]) -> String {
    let named = others
        .iter()
        .map(|other| {
            if *other == read {
                format!("another body of `{other}`")
            } else {
                format!("`{other}`")
            }
        })
        .collect::<Vec<_>>();
    let other = match named.as_slice() {
        [other] => format!("{other} has another value"),
        [first @ .., last] => format!("{} and {last} have other values", first.join(", ")),
        [] => String::new(),
    };
    let source = if others.contains(&read) {
        format!("one of the bodies of `{read}`")
    } else {
        format!("`{read}`")
    };
    format!(
        "Output `{output}` is on the border between parts. Its value comes from {source}; {other} \
         there. For the value of one part, use a point just inside it."
    )
}

/// How far the parts are apart, from the values of each part's elements at the point.
///
/// Elements of one part disagree at a point too, by more the coarser the mesh. The distance of
/// two parts is therefore that of their closest elements, by the largest component.
fn measure(coordinate: RecoveredFieldSample, parts: &[Vec<Vec<f64>>]) -> Sample {
    let scale = parts
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    let distance = |left: &[f64], right: &[f64]| {
        left.iter()
            .zip(right)
            .fold(0.0_f64, |largest, (a, b)| largest.max((a - b).abs()))
    };
    let distances = parts[1..]
        .iter()
        .map(|other| {
            other
                .iter()
                .flat_map(|value| parts[0].iter().map(|read| distance(read, value)))
                .reduce(f64::min)
                .unwrap_or(0.0)
        })
        .collect();
    Sample {
        coordinate,
        scale,
        distances,
    }
}

#[cfg(test)]
mod tests;
