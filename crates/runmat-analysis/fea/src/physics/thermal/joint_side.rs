//! Which bodies' temperature a run shows at the nodes of its finite-conductance joints.
use std::collections::{BTreeMap, BTreeSet};

use runmat_analysis_core::{
    AnalysisInterfaceKind, AnalysisModel, ObservationId, ObservationQuantity, ObservationRequest,
    ObservationSpec, ObservationTarget, ProcedureStep, PropertyRegionScope,
    ThermalInterfaceTransfer,
};
use runmat_meshing_core::{BoundaryFaceRole, PersistentEntityId, SolverMeshArtifact};

use crate::{
    diagnostics::{thermal::ThermalDiagnosticMessage, FeaDiagnostic, FeaDiagnosticSeverity},
    results::{
        field::RecoveredFieldSupport,
        observation::{outputs_on_joint, ObservationError},
    },
    topology::AnalysisProjection,
};

/// The study's name of a body: the region its material is assigned to, or its CAD name.
pub(crate) fn body_name<'a>(
    model: &AnalysisModel,
    region: &PersistentEntityId,
    provenance: impl IntoIterator<Item = &'a PersistentEntityId> + Clone,
) -> String {
    model
        .material_assignments
        .iter()
        .filter_map(|assignment| match assignment.target.scope() {
            PropertyRegionScope::Region(selection) => Some(selection),
            PropertyRegionScope::All => None,
        })
        // A region selected by a bare entity id has no name of its own.
        .filter(|selection| !selection.region_id().starts_with("persistent-entity:"))
        .find(|selection| {
            selection.matches_persistent_entity(region)
                || provenance
                    .clone()
                    .into_iter()
                    .any(|entity| selection.matches_persistent_entity(entity))
        })
        .map_or_else(
            || region.source_topology_id.clone(),
            |selection| selection.region_id().to_owned(),
        )
}

/// States the side shown at joint nodes; `None` without a finite-conductance joint. It is a
/// warning, which a run prints, when outputs of `step` give the temperature at a point on a joint.
pub(crate) fn diagnostic(
    model: &AnalysisModel,
    step: &ProcedureStep,
    projection: &AnalysisProjection,
    side: Option<&RecoveredFieldSupport>,
) -> Result<Option<FeaDiagnostic>, ObservationError> {
    let Some(RecoveredFieldSupport::InterfaceSide {
        regions,
        interfaces,
        ..
    }) = side
    else {
        return Ok(None);
    };
    let mut names = [BTreeSet::new(), BTreeSet::new()];
    for face in &projection.boundary_faces {
        if face.role != BoundaryFaceRole::ConformalInterface
            || !face
                .provenance
                .iter()
                .any(|entity| interfaces.binary_search(entity).is_ok())
        {
            continue;
        }
        for &element in &face.adjacent_element_indices {
            let element = &projection.elements[element];
            let second = regions.binary_search(&element.region_id).is_ok();
            names[usize::from(second)].insert((&element.region_id, &element.provenance));
        }
    }
    let [shown, other] = names.map(|bodies| {
        bodies
            .into_iter()
            .map(|(region, provenance)| body_name(model, region, provenance))
            .collect::<BTreeSet<_>>()
    });
    let outputs = outputs_on_joint(temperatures_at_points(step), projection, interfaces)?;
    Ok(Some(message(&shown, &other, &outputs)))
}

/// The outputs of `step` that give a temperature at one or several points.
fn temperatures_at_points(step: &ProcedureStep) -> impl Iterator<Item = &ObservationSpec> {
    step.observations
        .iter()
        .filter_map(ObservationRequest::spec)
        .filter(|spec| {
            spec.quantity == ObservationQuantity::Temperature
                && matches!(
                    spec.target,
                    ObservationTarget::Point { .. } | ObservationTarget::Path { .. }
                )
        })
}

/// The longest statement any joint of `mesh` can need, for the plan taken before the solve;
/// `None` without a finite-conductance joint.
pub(crate) fn diagnostic_bound(
    model: &AnalysisModel,
    step: &ProcedureStep,
    mesh: &SolverMeshArtifact,
) -> Option<FeaDiagnostic> {
    let finite = model.interfaces.iter().any(|interface| {
        matches!(&interface.kind, AnalysisInterfaceKind::ConjugateHeatTransfer(model)
            if model.transfer != ThermalInterfaceTransfer::Perfect)
    });
    if !finite {
        return None;
    }
    let bodies = mesh
        .topology
        .volume_elements
        .iter()
        .map(|element| (&element.region_id, &element.provenance))
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .map(|(region, provenance)| body_name(model, region, provenance))
        .collect();
    let outputs = temperatures_at_points(step)
        .map(|spec| &spec.observation_id)
        .collect::<Vec<_>>();
    Some(message(&bodies, &bodies, &outputs))
}

fn message(
    shown: &BTreeSet<String>,
    other: &BTreeSet<String>,
    outputs: &[&ObservationId],
) -> FeaDiagnostic {
    fn list(names: impl IntoIterator<Item = impl AsRef<str>>) -> String {
        names
            .into_iter()
            .map(|name| format!("`{}`", name.as_ref()))
            .collect::<Vec<_>>()
            .join(", ")
    }
    ThermalDiagnosticMessage::JointSide {
        shown: &list(shown),
        other: &list(other),
        outputs: &list(outputs.iter().map(|id| &id.0)),
    }
    .diagnostic(if outputs.is_empty() {
        FeaDiagnosticSeverity::Info
    } else {
        FeaDiagnosticSeverity::Warning
    })
}

/// A refused output, stated with the study's names of the bodies at the joint.
pub(crate) fn describe(
    refusal: &crate::results::observation::JointRefusal,
    model: &AnalysisModel,
    projection: &AnalysisProjection,
) -> String {
    refusal.describe(|region| {
        let element = projection
            .elements
            .iter()
            .find(|element| &element.region_id == region);
        body_name(
            model,
            region,
            element.into_iter().flat_map(|element| &element.provenance),
        )
    })
}
