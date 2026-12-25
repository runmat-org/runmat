//! Native recovered fields of statistical structural procedures on the canonical solver mesh.
//!
//! A random-response step's node displacement is its root-mean-square displacement, and its
//! element strain, stress and von Mises stress are their root-mean-square values; a
//! response-spectrum step's are its combined peak (envelope) values, estimated by the study's
//! modal and directional combination rules. These are the fields authored outputs of those steps
//! observe. They are recovered once, from the step's own solver result, into the family-neutral
//! volume-mesh catalog that the shared observation engine evaluates.

use runmat_analysis_core::{AnalysisField, FieldLocation, RecoveryPolicy, STATISTICAL_STEP_FIELDS};
use runmat_meshing_core::{MeshDimension, SolverMeshArtifact};

use super::{
    AnalysisExecutionError, AnalysisExecutionResult, FieldRecoveryCost, FieldRecoveryPlan,
    FieldRecoveryRequest, FieldRecoveryRequirement, FieldRecoverySource, FieldTopologyIdentity,
    SolverResultIdentity, StepIdentity,
};
use crate::post::StatisticalFieldQuantity;
use crate::results::field::{
    RecoveredField, RecoveredFieldArtifact, RecoveredFieldDefinition, RecoveredFieldEntityCounts,
    RecoveredFieldEntityDomain, RecoveredFieldNumericRepresentation, RecoveredFieldSample,
};
use crate::topology::AnalysisProjection;

/// One statistic field of a statistical step, in canonical mesh order.
pub struct StatisticalFieldValues<'a> {
    pub quantity: StatisticalFieldQuantity,
    pub field_id: String,
    pub shape: &'a [usize],
    pub values: &'a [f64],
}

/// The declaration of `quantity` for a statistical step, or none for a quantity outside
/// [`STATISTICAL_STEP_FIELDS`]: rotations and shell or beam resultants have no solid-mesh
/// observation domain here.
pub(super) fn definition(
    quantity: StatisticalFieldQuantity,
    field_id: &str,
) -> AnalysisExecutionResult<Option<RecoveredFieldDefinition>> {
    let observed = quantity.observation_quantity();
    let location = quantity.location();
    if !STATISTICAL_STEP_FIELDS.contains(&(observed, location)) {
        return Ok(None);
    }
    let domain = match location {
        FieldLocation::Node => RecoveredFieldEntityDomain::Nodes,
        FieldLocation::Element => RecoveredFieldEntityDomain::VolumeElements,
        _ => {
            return Err(invalid(
                "statistical fields live on nodes or volume elements",
            ))
        }
    };
    RecoveredFieldDefinition::new(
        field_id,
        observed,
        location,
        domain,
        observed.canonical_value_shape(),
        RecoveredFieldNumericRepresentation::Real,
    )
    .map(Some)
    .map_err(invalid)
}

fn entity_count(
    domain: RecoveredFieldEntityDomain,
    projection: &AnalysisProjection,
) -> AnalysisExecutionResult<u64> {
    let count = match domain {
        RecoveredFieldEntityDomain::Nodes => projection.nodes.len(),
        RecoveredFieldEntityDomain::VolumeElements => projection.elements.len(),
        _ => {
            return Err(invalid(
                "statistical fields live on nodes or volume elements",
            ))
        }
    };
    u64::try_from(count).map_err(|_| invalid("statistical field entity count overflows"))
}

/// The entities of the solver mesh. A shell mesh holds its elements as faces and a beam mesh holds
/// them as edges; neither has volume elements.
fn field_entity_counts(
    mesh: &SolverMeshArtifact,
    projection: &AnalysisProjection,
) -> RecoveredFieldEntityCounts {
    let (beam_elements, shell_elements) = match mesh.resolved_request.dimension {
        MeshDimension::Solid => (0, 0),
        MeshDimension::Surface => (0, mesh.topology.boundary_faces.len()),
        MeshDimension::Curve => (mesh.topology.boundary_edges.len(), 0),
    };
    RecoveredFieldEntityCounts {
        oriented_faces: 0,
        nodes: projection.nodes.len(),
        volume_elements: projection.elements.len(),
        volume_integration_points: 0,
        oriented_edges: 0,
        beam_elements,
        shell_elements,
        connectors: 0,
        constraint_groups: 0,
    }
}

/// The recovery request of a statistical step's fields: one native requirement per field, on
/// the canonical volume mesh, sourced from the step's own solver result.
pub fn statistical_field_request(
    producer: StepIdentity,
    source: SolverResultIdentity,
    mesh: &SolverMeshArtifact,
    fields: &[StatisticalFieldValues<'_>],
) -> AnalysisExecutionResult<FieldRecoveryRequest> {
    let projection = AnalysisProjection::derive(mesh).map_err(invalid)?;
    let mut requirements = Vec::new();
    for field in fields {
        let Some(definition) = definition(field.quantity, &field.field_id)? else {
            continue;
        };
        let count = entity_count(definition.entity_domain(), &projection)?;
        requirements.push(FieldRecoveryRequirement {
            support: Default::default(),
            quantity: definition.quantity(),
            source_location: definition.location(),
            output_location: definition.location(),
            recovery: RecoveryPolicy::Native,
            value_shape: definition.value_shape().clone(),
            entity_domain: definition.entity_domain(),
            cost: FieldRecoveryCost {
                source_entity_count: count,
                output_entity_count: count,
                topology_incidence_count: 0,
                arithmetic_operation_count: count,
            },
        });
    }
    if requirements.is_empty() {
        return Err(invalid("statistical step publishes no observable field"));
    }
    FieldRecoveryRequest::new(
        producer,
        FieldRecoverySource::SolverResult(source),
        FieldTopologyIdentity::VolumeMesh {
            mesh_digest: mesh.canonical_digest,
        },
        FieldRecoveryPlan { requirements },
    )
}

/// The recovered field artifact for `request`, built from the statistical step's own values.
pub fn statistical_recovered_fields(
    request: &FieldRecoveryRequest,
    mesh: &SolverMeshArtifact,
    fields: &[StatisticalFieldValues<'_>],
) -> AnalysisExecutionResult<RecoveredFieldArtifact> {
    let projection = AnalysisProjection::derive(mesh).map_err(invalid)?;
    let mut recovered = Vec::new();
    for field in fields {
        let Some(definition) = definition(field.quantity, &field.field_id)? else {
            continue;
        };
        let count = entity_count(definition.entity_domain(), &projection)? as usize;
        if field.shape.first() != Some(&count) {
            return Err(invalid(
                "statistical field shape differs from the canonical mesh projection",
            ));
        }
        let layout = definition.layout();
        recovered.push(
            RecoveredField::new(
                definition,
                RecoveredFieldSample::Final,
                AnalysisField::host_f64(
                    field.field_id.clone(),
                    layout,
                    field.shape.to_vec(),
                    field.values.to_vec(),
                ),
            )
            .map_err(invalid)?,
        );
    }
    let artifact = RecoveredFieldArtifact::new(
        request.identity(),
        request.source,
        request.topology.discretization_digest(),
        field_entity_counts(mesh, &projection),
        recovered,
    )
    .map_err(invalid)?;
    request.plan.validate_definitions(
        artifact
            .fields()
            .iter()
            .map(|field| field.definition().clone()),
    )?;
    Ok(artifact)
}

fn invalid(error: impl std::fmt::Display) -> AnalysisExecutionError {
    AnalysisExecutionError::Invalid(error.to_string())
}

/// The root-mean-square fields of a random-response result.
pub fn random_response_statistical_fields(
    result: &crate::solve::dynamics::ModalRandomResponseResult,
) -> Vec<StatisticalFieldValues<'_>> {
    result
        .fields()
        .iter()
        .map(|field| StatisticalFieldValues {
            quantity: field.quantity(),
            field_id: StatisticalProcedure::RandomResponse.field_id(field.quantity()),
            shape: field.shape(),
            values: field.rms(),
        })
        .collect()
}

/// The statistical procedure whose step fields a recovery copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatisticalProcedure {
    /// Root-mean-square response to a random excitation.
    RandomResponse,
    /// Combined peak (envelope) response to a response spectrum.
    ResponseSpectrum,
}

impl StatisticalProcedure {
    pub fn field_id(self, quantity: StatisticalFieldQuantity) -> String {
        match self {
            Self::RandomResponse => {
                crate::contracts::RandomResponseFieldSelector::root_mean_square(quantity).field_id()
            }
            Self::ResponseSpectrum => {
                crate::contracts::ResponseSpectrumFieldSelector::Deformation(quantity).field_id()
            }
        }
    }
}

/// Field definitions a statistical recovery `request` publishes, in requirement order;
/// resource planning profiles these before any value is recovered.
pub fn statistical_field_definitions(
    procedure: StatisticalProcedure,
    request: &FieldRecoveryRequest,
) -> AnalysisExecutionResult<Vec<RecoveredFieldDefinition>> {
    request.validate()?;
    request
        .plan
        .requirements
        .iter()
        .map(|requirement| {
            let quantity = StatisticalFieldQuantity::ALL
                .into_iter()
                .find(|quantity| quantity.observation_quantity() == requirement.quantity)
                .ok_or_else(|| invalid("statistical recovery quantity is unsupported"))?;
            definition(quantity, &procedure.field_id(quantity))?
                .ok_or_else(|| invalid("statistical recovery quantity is unsupported"))
        })
        .collect()
}

/// The combined-peak deformation fields of a response-spectrum recovery. A response that is not
/// convertible to displacement has none; [`ResponseSpectrumDeformationRecovery`] says why.
///
/// [`ResponseSpectrumDeformationRecovery`]: crate::solve::dynamics::ResponseSpectrumDeformationRecovery
pub fn response_spectrum_statistical_fields(
    recovery: &crate::solve::dynamics::ResponseSpectrumFieldRecovery,
) -> Vec<StatisticalFieldValues<'_>> {
    recovery
        .fields()
        .unwrap_or_default()
        .iter()
        .map(|field| StatisticalFieldValues {
            quantity: field.quantity(),
            field_id: StatisticalProcedure::ResponseSpectrum.field_id(field.quantity()),
            shape: field.shape(),
            values: field.values(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use runmat_analysis_core::ProcedureStep;
    use runmat_meshing_core::{BoundaryFaceRole, FieldTopologyLocation, StableDigest};

    use super::*;
    use crate::execution::SequenceIdentity;

    /// The surface or the edges of a tetrahedron as a shell or beam mesh, without volume elements.
    fn mesh(dimension: MeshDimension) -> SolverMeshArtifact {
        let mut mesh =
            crate::assembly::solver_solid::tests::artifact(runmat_meshing_core::ElementOrder::Tet4);
        mesh.resolved_request.dimension = dimension;
        if dimension != MeshDimension::Solid {
            let topology = &mut mesh.topology;
            topology.volume_elements.clear();
            topology.neighbors.clear();
            topology.regions.clear();
            for face in &mut topology.boundary_faces {
                face.adjacent_volume_element_ids.clear();
                face.role = BoundaryFaceRole::Exterior;
            }
            if dimension == MeshDimension::Curve {
                topology.boundary_faces.clear();
                for edge in &mut topology.boundary_edges {
                    edge.adjacent_boundary_face_ids.clear();
                }
            }
            for map in &mut topology.field_topologies {
                if map.location == FieldTopologyLocation::VolumeElement
                    || (map.location == FieldTopologyLocation::BoundaryFace
                        && dimension == MeshDimension::Curve)
                {
                    map.ordered_entity_ids.clear();
                }
            }
        }
        mesh.canonical_digest = StableDigest::ZERO;
        mesh.seal_canonical_digest().unwrap();
        mesh
    }

    #[test]
    fn displacement_statistics_are_recovered_on_solid_shell_and_beam_meshes() {
        let mut model =
            crate::fixtures::fixture_model(crate::fixtures::FixtureId::CantileverLinearStatic);
        model.sequence.steps = vec![ProcedureStep::structural_modal("random".to_string())];
        let sequence = SequenceIdentity::from_solver_contract(&model.sequence).unwrap();
        let producer =
            StepIdentity::from_solver_contract(sequence, &model.sequence.steps[0]).unwrap();
        let source = SolverResultIdentity::from_step_result(
            producer,
            runmat_execution::Digest::sha256(b"statistics"),
        )
        .unwrap();
        for (dimension, volumes, shells, beams) in [
            (MeshDimension::Solid, 1, 0, 0),
            (MeshDimension::Surface, 0, 4, 0),
            (MeshDimension::Curve, 0, 0, 6),
        ] {
            let mesh = mesh(dimension);
            let nodes = mesh.topology.nodes.len();
            let shape = [nodes, 3];
            let values = vec![1.0; 3 * nodes];
            let fields = [StatisticalFieldValues {
                quantity: StatisticalFieldQuantity::Displacement,
                field_id: StatisticalProcedure::RandomResponse
                    .field_id(StatisticalFieldQuantity::Displacement),
                shape: &shape,
                values: &values,
            }];
            let request = statistical_field_request(producer, source, &mesh, &fields).unwrap();
            let artifact = statistical_recovered_fields(&request, &mesh, &fields)
                .unwrap_or_else(|error| panic!("{dimension:?}: {error}"));
            assert_eq!(artifact.fields().len(), 1);
            let counts = field_entity_counts(&mesh, &AnalysisProjection::derive(&mesh).unwrap());
            assert_eq!(
                (
                    counts.nodes,
                    counts.volume_elements,
                    counts.shell_elements,
                    counts.beam_elements
                ),
                (nodes, volumes, shells, beams)
            );
        }
    }
}
