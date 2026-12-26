//! The applied-load and reaction balance a static structural run publishes, and the check that
//! a static step actually loads the structure.
use std::collections::BTreeSet;

use runmat_analysis_core::{AnalysisConnector, ExcitationCaseSelection, ProcedureStep};
use runmat_meshing_core::SolverMeshArtifact;

use crate::{
    connectors::{CanonicalConnectorEntry, CanonicalStructuralConnectorResult},
    constraints::{
        CanonicalStructuralConstraintPlan, CanonicalStructuralConstraintResult, ConstraintViolation,
    },
    contracts::{
        FeaRunError, StructuralAppliedLoad, StructuralLoadBalance, StructuralSupportReaction,
    },
    excitation::{
        RealizedExcitationKind, RealizedExcitationTarget, RealizedExcitations,
        SpatialProjectionBalance, SpatialProjectionEvidence,
    },
    topology::AnalysisProjection,
};

pub(super) fn structural_load_balance(
    excitations: &RealizedExcitations,
    evidence: &[SpatialProjectionEvidence],
    constraint_plan: &CanonicalStructuralConstraintPlan,
    constraint_result: &CanonicalStructuralConstraintResult,
    connectors: &[AnalysisConnector],
    connector_result: &CanonicalStructuralConnectorResult,
    mesh: Option<&SolverMeshArtifact>,
) -> Result<StructuralLoadBalance, FeaRunError> {
    let needs_area = excitations.iter().any(|load| {
        matches!(
            load.kind,
            RealizedExcitationKind::Pressure(_) | RealizedExcitationKind::Traction(_)
        )
    });
    let projection = match mesh {
        Some(mesh) if needs_area => Some(
            AnalysisProjection::derive(mesh)
                .map_err(|error| FeaRunError::Assembly(error.to_string()))?,
        ),
        _ => None,
    };
    let loads = excitations
        .iter()
        .filter(|load| load.kind.is_structural_load())
        .map(|load| {
            let own = evidence
                .iter()
                .filter(|item| item.excitation_id == load.excitation_id.0);
            let net_force_n = own.clone().fold([0.0; 3], |sum, item| match item.balance {
                SpatialProjectionBalance::VectorResultant {
                    requested_resultant,
                    ..
                } => std::array::from_fn(|axis| sum[axis] + requested_resultant.real[axis]),
                SpatialProjectionBalance::ScalarIntegral { .. } => sum,
            });
            let loaded_area_m2 = match (&load.target, projection.as_ref()) {
                (RealizedExcitationTarget::Region(target), Some(projection))
                    if matches!(
                        load.kind,
                        RealizedExcitationKind::Pressure(_) | RealizedExcitationKind::Traction(_)
                    ) =>
                {
                    Some(
                        projection
                            .boundary_faces
                            .iter()
                            .filter(|face| {
                                face.provenance
                                    .iter()
                                    .any(|entity| target.matches_persistent_entity(entity))
                            })
                            .map(|face| face.area_m2.canonical_value())
                            .sum::<f64>(),
                    )
                }
                _ => None,
            };
            let integrated_magnitude_n = match (&load.kind, loaded_area_m2) {
                (RealizedExcitationKind::Pressure(value), Some(area)) => {
                    value.real.hypot(value.imaginary) * area
                }
                (RealizedExcitationKind::Traction(value), Some(area)) => norm(value.real) * area,
                _ => norm(net_force_n),
            };
            StructuralAppliedLoad {
                load_id: load.excitation_id.0.clone(),
                kind: load_kind(&load.kind).to_string(),
                region_id: load.target.solver_region_id().map(str::to_string),
                net_force_n,
                integrated_magnitude_n,
                loaded_area_m2,
                face_count: own.clone().map(|item| item.resolved_entity_count).sum(),
                node_count: own.map(|item| item.resolved_node_count).sum(),
            }
        })
        .collect();
    let supports = constraint_result
        .groups
        .iter()
        .map(|group| {
            let (faces, nodes) = constraint_plan
                .groups
                .iter()
                .filter(|planned| planned.constraint_id == group.constraint_id)
                .flat_map(|planned| &planned.targets)
                .fold(
                    (
                        BTreeSet::new(),
                        BTreeSet::<&runmat_meshing_core::StableDigest>::new(),
                    ),
                    |(mut faces, mut nodes), target| {
                        faces.extend(target.matched_entities.iter());
                        nodes.extend(target.matched_node_identities.iter());
                        (faces, nodes)
                    },
                );
            StructuralSupportReaction {
                constraint_id: group.constraint_id.clone(),
                reaction_force_n: group.resultant_force_newtons,
                face_count: faces.len(),
                node_count: nodes.len(),
            }
        })
        .collect();
    Ok(StructuralLoadBalance::new(
        loads,
        supports,
        constraint_result.resultant_force_newtons,
        ground_connector_reactions(connectors, connector_result, mesh),
    )
    .measured_against_held_force(held_force_n(constraint_result)))
}

/// The largest force that one constraint carries each way: half the sum of its force
/// magnitudes, which the net force of the constraint hides when they cancel.
fn held_force_n(constraints: &CanonicalStructuralConstraintResult) -> f64 {
    constraints
        .groups
        .iter()
        .map(|group| {
            group
                .row_reactions
                .iter()
                .filter(|row| matches!(row.violation, ConstraintViolation::DisplacementMeters(_)))
                .map(|row| row.generalized_reaction.abs())
                .sum::<f64>()
                / 2.0
        })
        .fold(0.0, f64::max)
}

/// The connectors that hold the structure to ground. An axial spring or dashpot pulls on two
/// points of the structure with equal and opposite forces, so it carries no load out of it.
fn ground_connector_reactions(
    connectors: &[AnalysisConnector],
    result: &CanonicalStructuralConnectorResult,
    mesh: Option<&SolverMeshArtifact>,
) -> Vec<StructuralSupportReaction> {
    result
        .plan
        .entries
        .iter()
        .zip(&result.responses)
        .filter_map(|(entry, response)| {
            let node_count = match entry {
                CanonicalConnectorEntry::AxialSpring { .. }
                | CanonicalConnectorEntry::AxialDashpot { .. } => return None,
                CanonicalConnectorEntry::IsotropicGroundSpring { .. } => 1,
                CanonicalConnectorEntry::SurfaceNormalFoundation { quadrature, .. } => quadrature
                    .iter()
                    .flat_map(|point| point.nodes.iter().map(|node| node.node_index))
                    .collect::<BTreeSet<_>>()
                    .len(),
            };
            Some(StructuralSupportReaction {
                constraint_id: response.connector_id().to_owned(),
                reaction_force_n: response.resultant_force_newtons(),
                face_count: selected_entity_count(connectors, entry.connector_id(), mesh),
                node_count,
            })
        })
        .collect()
}

/// Geometry entities the connector's target selects, counted as for a constraint.
fn selected_entity_count(
    connectors: &[AnalysisConnector],
    connector_id: &str,
    mesh: Option<&SolverMeshArtifact>,
) -> usize {
    let (Some(connector), Some(mesh)) = (
        connectors
            .iter()
            .find(|connector| connector.connector_id == connector_id),
        mesh,
    ) else {
        return 0;
    };
    let mut entities = BTreeSet::new();
    connector.kind.visit_targets(|target| {
        entities.extend(
            mesh.topology
                .boundary_faces
                .iter()
                .flat_map(|face| &face.provenance)
                .chain(mesh.topology.nodes.iter().flat_map(|node| &node.provenance))
                .filter(|entity| target.matches_persistent_entity(entity)),
        );
    });
    entities.len()
}

/// A static step whose assembled load vector and solution are both identically zero applied
/// nothing to the structure: no load, prescribed displacement or thermal strain reached it.
/// Every output would then report the unloaded state, and every assessment of it would pass.
/// A load the author wrote as zero is the one exception. A nonzero load vector with a zero
/// solution is a real result: a fully restrained body under thermal strain, or a load applied
/// only on supported degrees of freedom, carries its load in the reactions.
pub(super) fn require_loaded_solution(
    step: &ProcedureStep,
    excitations: &RealizedExcitations,
    physical_load: &[f64],
    solution: &[f64],
) -> Result<(), FeaRunError> {
    if physical_load.iter().any(|value| *value != 0.0)
        || solution.iter().any(|value| *value != 0.0)
        || excitations
            .iter()
            .any(|load| load.kind.structural_value_is_zero() == Some(true))
    {
        return Ok(());
    }
    let step_id = step.step_id.as_str();
    let remedy = match &step.excitation_case_selection {
        ExcitationCaseSelection::All => "Check that each load targets a loaded region; write a load as zero explicitly to run an unloaded step".to_owned(),
        ExcitationCaseSelection::Only(cases) => {
            let cases = cases
                .iter()
                .map(|case| case.0.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            format!("The step writes `load_cases = [{cases}]`: list a load case that loads the structure, or remove the line to apply every load")
        }
    };
    Err(FeaRunError::InvalidModel(format!(
        "static step `{step_id}` applies no load: no load, prescribed displacement or thermal strain reaches the structure, so every displacement is zero. {remedy}"
    )))
}

fn load_kind(kind: &RealizedExcitationKind) -> &'static str {
    match kind {
        RealizedExcitationKind::Force(_) => "force",
        RealizedExcitationKind::Moment(_) => "moment",
        RealizedExcitationKind::Traction(_) => "traction",
        RealizedExcitationKind::Pressure(_) => "pressure",
        RealizedExcitationKind::BodyForce(_) => "body_force",
        RealizedExcitationKind::BodyForceField(_) => "body_force_field",
        _ => "other",
    }
}

fn norm(value: [f64; 3]) -> f64 {
    value.iter().map(|v| v * v).sum::<f64>().sqrt()
}
