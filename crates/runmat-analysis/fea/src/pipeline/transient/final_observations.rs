//! Study outputs at the end time of a transient step, read from its recovered fields.
use runmat_analysis_core::{
    AnalysisField, AnalysisModel, AnalysisProcedure, FieldLocation, ObservationQuantity,
    ObservationRequest, PhysicsFamily, ProcedureStep, SamplingPolicy,
};
use runmat_meshing_core::SolverMeshArtifact;

use super::{TRANSIENT_ACCELERATION_HISTORY_SOURCE, TRANSIENT_VELOCITY_HISTORY_SOURCE};
use crate::{
    connectors::CanonicalStructuralConnectorResult,
    constraints::CanonicalStructuralConstraintPlan,
    contracts::{FeaRunError, FeaRunResult},
    post::{
        connector_observable_field_definitions,
        fields::{structural_observable_field_definitions, take_structural_observable_fields},
        recover_connector_observable_fields,
    },
    results::{
        field::{
            RecoveredField, RecoveredFieldCatalog, RecoveredFieldDefinition,
            RecoveredFieldEntityDomain, RecoveredFieldError, RecoveredFieldNumericRepresentation,
            RecoveredFieldSample, StructuralRecoveredFieldTopology,
        },
        observation::{
            evaluate_structural_observations_with_borders,
            resolve_structural_observation_plan_with_connectors, ObservationLimits,
        },
    },
};

pub(super) struct FinalObservationInputs<'a> {
    pub model: &'a AnalysisModel,
    pub mesh: Option<&'a SolverMeshArtifact>,
    pub step: &'a ProcedureStep,
    pub velocity: Option<&'a AnalysisField>,
    pub acceleration: Option<&'a AnalysisField>,
}

fn is_final(request: &ObservationRequest) -> bool {
    !matches!(request, ObservationRequest::History(_))
        && request
            .spec()
            .is_some_and(|spec| spec.sampling == SamplingPolicy::Final)
}

fn nodal_motion_definition(
    field_id: &str,
    quantity: ObservationQuantity,
) -> Result<RecoveredFieldDefinition, RecoveredFieldError> {
    RecoveredFieldDefinition::new(
        field_id,
        quantity,
        FieldLocation::Node,
        RecoveredFieldEntityDomain::Nodes,
        quantity.canonical_value_shape(),
        RecoveredFieldNumericRepresentation::Real,
    )
}

/// The fields a structural transient step can report, whatever its mesh. Reactions grouped by
/// constraint are absent: this procedure recovers reactions per node.
pub(crate) fn transient_field_definition_inventory(
) -> Result<Vec<RecoveredFieldDefinition>, RecoveredFieldError> {
    let mut definitions = structural_observable_field_definitions()?;
    definitions.retain(|definition| {
        definition.entity_domain() != RecoveredFieldEntityDomain::ConstraintGroups
    });
    definitions.extend(connector_observable_field_definitions()?);
    definitions.push(nodal_motion_definition(
        TRANSIENT_VELOCITY_HISTORY_SOURCE,
        ObservationQuantity::Velocity,
    )?);
    definitions.push(nodal_motion_definition(
        TRANSIENT_ACCELERATION_HISTORY_SOURCE,
        ObservationQuantity::Acceleration,
    )?);
    // Histories name connector forces by the general reaction quantity.
    definitions.push(RecoveredFieldDefinition::new(
        super::TRANSIENT_CONNECTOR_FORCE_HISTORY_SOURCE,
        ObservationQuantity::ReactionForce,
        FieldLocation::Connector,
        RecoveredFieldEntityDomain::Connectors,
        ObservationQuantity::ReactionForce.canonical_value_shape(),
        RecoveredFieldNumericRepresentation::Real,
    )?);
    Ok(definitions)
}

/// Whether `step` is solved by the linear transient pipeline.
pub(crate) fn is_structural_transient(step: &ProcedureStep) -> bool {
    step.family == PhysicsFamily::Structural
        && step.procedure == AnalysisProcedure::TransientResponse
}

pub(super) fn evaluate(
    input: FinalObservationInputs<'_>,
    connectors: &CanonicalStructuralConnectorResult,
    run: &mut FeaRunResult,
) -> Result<(), FeaRunError> {
    let mut terminal = input.step.clone();
    terminal.observations.retain(is_final);
    if terminal.observations.is_empty() {
        return Ok(());
    }
    // Recovery relabels the fields it takes, so it works on a copy of this one state.
    let mut recovered =
        take_structural_observable_fields(&mut run.fields.clone()).map_err(error)?;
    recovered.extend(recover_connector_observable_fields(connectors).map_err(error)?);
    for (field, quantity) in [
        (input.velocity, ObservationQuantity::Velocity),
        (input.acceleration, ObservationQuantity::Acceleration),
    ] {
        let Some(field) = field else { continue };
        recovered.push(
            nodal_motion_definition(&field.field_id, quantity)
                .and_then(|definition| {
                    RecoveredField::new(definition, RecoveredFieldSample::Final, field.clone())
                })
                .map_err(error)?,
        );
    }
    let constraints = CanonicalStructuralConstraintPlan::compile_for_model(input.model, input.mesh)
        .map_err(error)?;
    let mut topology =
        StructuralRecoveredFieldTopology::derive(input.model, input.mesh).map_err(error)?;
    topology.entity_counts.constraint_groups = constraints.groups.len();
    topology.entity_counts.connectors = connectors.responses.len();
    let catalog = RecoveredFieldCatalog::new_for_topology(
        topology.identity.discretization_digest(),
        topology.entity_counts,
        recovered,
    )
    .map_err(error)?;
    let definitions = catalog
        .fields()
        .iter()
        .map(|field| field.definition().clone())
        .collect::<Vec<_>>();
    let plan = resolve_structural_observation_plan_with_connectors(
        &terminal,
        input.model,
        input.mesh,
        &constraints,
        &connectors.plan,
        &definitions,
        ObservationLimits::default(),
    )
    .map_err(error)?;
    let (observations, border_points) =
        evaluate_structural_observations_with_borders(&plan, input.model, input.mesh, &catalog)
            .map_err(error)?;
    run.observations = observations;
    run.diagnostics.extend(border_points);
    Ok(())
}

fn error(error: impl std::fmt::Display) -> FeaRunError {
    FeaRunError::Observation(error.to_string())
}
