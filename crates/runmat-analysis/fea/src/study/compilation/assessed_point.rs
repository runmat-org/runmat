//! A limit on a value sampled at a point has to judge one part's value. Where two parts meet,
//! each has its own stress, strain or flux, so the study stops there before the solve and names
//! the parts. An output without a limit keeps its value, and a limit on the largest or smallest of
//! several samples at the point is judged by the element that gave them.
use runmat_analysis_core::{
    AnalysisModel, AuthoredAssessment, AuthoredOutput, FieldLocation, ObservationQuantity,
    ObservationSpec, ObservationTarget, PropertyRegionScope, SeriesReduction,
};
use runmat_meshing_core::SolverMeshArtifact;

use super::AnalysisStudyCompilationError as Error;
use crate::topology::{AnalysisProjection, PartAtPoint, ProjectedElement};

pub(super) fn refuse_between_parts(
    assessments: &[AuthoredAssessment],
    outputs: &[AuthoredOutput],
    model: &AnalysisModel,
    mesh: &SolverMeshArtifact,
) -> Result<(), Error> {
    if assessments.is_empty() {
        return Ok(());
    }
    let observations =
        runmat_analysis_core::lower_authored_observations(outputs, &model.sequence.steps)
            .map_err(|error| Error::InvalidOutputs(error.to_string()))?;
    let mut projection = None;
    for assessment in assessments {
        let Some((spec, position)) = observations
            .iter()
            .filter(|observation| observation.request.observation_id().0 == assessment.output_id)
            .filter_map(|observation| observation.request.spec())
            .filter(|spec| !reduced_over_samples(spec))
            .find_map(|spec| match &spec.target {
                ObservationTarget::Point { position } => Some((spec, position.canonical_value())),
                _ => None,
            })
        else {
            continue;
        };
        if projection.is_none() {
            let derived = AnalysisProjection::derive(mesh)
                .map_err(|error| Error::InvalidMesh(error.to_string()))?;
            projection = Some(derived);
        }
        let Some(projection) = &projection else {
            continue;
        };
        let parts = projection
            .parts_at_point(position)
            .map_err(|error| Error::InvalidMesh(error.to_string()))?;
        if parts.len() < 2 || one_value_for_all(spec, &parts) {
            continue;
        }
        let names = parts
            .iter()
            .map(|part| format!("`{}`", part_name(model, part.element)))
            .collect::<Vec<_>>()
            .join(" and ");
        return Err(Error::AssessedPointBetweenParts {
            assessment_id: assessment.assessment_id.clone(),
            output_id: assessment.output_id.clone(),
            parts: names,
            advice: advice(spec),
        });
    }
    Ok(())
}

fn reduced_over_samples(spec: &ObservationSpec) -> bool {
    spec.reduction
        .as_ref()
        .is_some_and(|reduction| reduction.series != SeriesReduction::None)
}

/// Whether the parts share the mesh nodes at the point and the quantity has one value at a node.
/// Where a joint's resistance makes the temperature jump, a point on it reads one body, and the run
/// says which.
fn one_value_for_all(spec: &ObservationSpec, parts: &[PartAtPoint<'_>]) -> bool {
    let at_nodes = spec.source_location == FieldLocation::Node
        && matches!(
            spec.quantity,
            ObservationQuantity::Displacement
                | ObservationQuantity::Velocity
                | ObservationQuantity::Acceleration
                | ObservationQuantity::ElectricPotential
                | ObservationQuantity::Temperature
                | ObservationQuantity::AcousticPressure
        );
    at_nodes && parts.windows(2).all(|pair| pair[0].nodes == pair[1].nodes)
}

fn advice(spec: &ObservationSpec) -> &'static str {
    match (spec.source_location, spec.quantity) {
        // A node on the border holds the larger of the parts' stresses, and the values of the
        // elements beside it are interpolated from that node.
        (
            FieldLocation::Node,
            ObservationQuantity::Stress | ObservationQuantity::VonMisesStress,
        ) => "read the element stress (`field.element`) at a point just inside the part to judge",
        _ => "move the point just inside the part to judge",
    }
}

/// The study's name of a part: the region its material is assigned to, or its CAD identity.
fn part_name(model: &AnalysisModel, part: &ProjectedElement) -> String {
    model
        .material_assignments
        .iter()
        .filter_map(|assignment| match assignment.target.scope() {
            PropertyRegionScope::Region(selection) => Some(selection),
            PropertyRegionScope::All => None,
        })
        .filter(|selection| !selection.region_id().starts_with("persistent-entity:"))
        .find(|selection| {
            std::iter::once(&part.region_id)
                .chain(&part.provenance)
                .any(|entity| selection.matches_persistent_entity(entity))
        })
        .map_or_else(
            || part.region_id.source_topology_id.clone(),
            |selection| selection.region_id().to_owned(),
        )
}

#[cfg(test)]
mod tests;
