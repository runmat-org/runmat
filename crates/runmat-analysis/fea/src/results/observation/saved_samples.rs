//! An output that states the value at the end of a run, evaluated at every time the run saved.
//!
//! The output's own observation reads one saved field at a time, as it read the field at the end:
//! the same target, component, recovery and reduction. Nothing is solved or recovered here.
use runmat_analysis_core::{
    AnalysisField, AnalysisModel, AnalysisProcedure, FieldLocation, IndependentDomain,
    ObservationQuantity, ObservationRequest, PhysicsFamily, ProcedureStep, SamplingPolicy,
};
use runmat_meshing_core::SolverMeshArtifact;

use super::{
    evaluate::evaluate_observations_for_topology,
    resolve::{bind_request_field, resolve_observation_plan_for_topology},
    topology::ObservationTopology,
    ObservationError, ObservationLimits, ObservationResult, ResolvedObservationPlan,
};
use crate::{
    contracts::{
        fea_thermal_energy_storage_rate_field_id, fea_thermal_heat_flux_field_id,
        fea_thermal_temperature_field_id, fea_thermal_temperature_gradient_field_id,
        fea_transient_acceleration_field_id, fea_transient_snapshot_field_id,
        fea_transient_velocity_field_id,
    },
    results::field::{
        RecoveredField, RecoveredFieldCatalog, RecoveredFieldDefinition, RecoveredFieldSample,
    },
};

/// The entities of the solved mesh that saved fields hold values on.
pub struct SavedSampleTopology(ObservationTopology<'static>);

impl SavedSampleTopology {
    pub fn derive(
        model: &AnalysisModel,
        mesh: &SolverMeshArtifact,
    ) -> Result<Self, ObservationError> {
        ObservationTopology::derive(model, Some(mesh)).map(Self)
    }
}

/// One output bound to the field family its run saves at every computed time.
pub struct SavedSampleOutput {
    plan: ResolvedObservationPlan,
    definition: RecoveredFieldDefinition,
}

/// The saved field that carries `definition` at computed time `index`, when a run through time
/// saves one there.
fn saved_field_id(definition: &RecoveredFieldDefinition, index: usize) -> Option<String> {
    match (definition.quantity(), definition.location()) {
        (ObservationQuantity::Temperature, _) => Some(fea_thermal_temperature_field_id(index)),
        (ObservationQuantity::TemperatureGradient, _) => {
            Some(fea_thermal_temperature_gradient_field_id(index))
        }
        (ObservationQuantity::HeatFlux, _) => Some(fea_thermal_heat_flux_field_id(index)),
        (ObservationQuantity::ThermalEnergyStorageRateDensity, _) => {
            Some(fea_thermal_energy_storage_rate_field_id(index))
        }
        (ObservationQuantity::Velocity, FieldLocation::Node) => {
            Some(fea_transient_velocity_field_id(index))
        }
        (ObservationQuantity::Acceleration, FieldLocation::Node) => {
            Some(fea_transient_acceleration_field_id(index))
        }
        _ => fea_transient_snapshot_field_id(definition.field_id(), index),
    }
}

/// The fields `step` saves at every computed time; empty for a step that isn't covered.
fn saved_definitions(
    step: &ProcedureStep,
) -> Result<Vec<RecoveredFieldDefinition>, ObservationError> {
    if !matches!(
        step.independent_domain,
        IndependentDomain::TimeSeconds { .. }
    ) {
        return Ok(Vec::new());
    }
    let mut definitions = match (step.family, step.procedure) {
        (PhysicsFamily::Structural, AnalysisProcedure::TransientResponse) => {
            crate::pipeline::transient::transient_field_definition_inventory()
        }
        (PhysicsFamily::Structural, AnalysisProcedure::Impact) => {
            crate::pipeline::impact::field_definition_inventory()
        }
        (PhysicsFamily::Thermal, AnalysisProcedure::TransientResponse) => {
            crate::physics::thermal::history_fields::definitions()
        }
        _ => return Ok(Vec::new()),
    }
    .map_err(|error| ObservationError::Invalid(error.to_string()))?;
    definitions.retain(|definition| saved_field_id(definition, 0).is_some());
    Ok(definitions)
}

impl SavedSampleOutput {
    /// Binds `request`, an output of `step` at its end. `None` when the step doesn't save the
    /// field the output reads at every computed time.
    pub fn resolve(
        step: &ProcedureStep,
        request: &ObservationRequest,
        topology: &SavedSampleTopology,
    ) -> Result<Option<Self>, ObservationError> {
        if request
            .spec()
            .is_none_or(|spec| spec.sampling != SamplingPolicy::Final)
        {
            return Ok(None);
        }
        let mut step = step.clone();
        step.observations = vec![request.clone()];
        let definitions = saved_definitions(&step)?;
        let definition = match bind_request_field(&step, request, definitions.iter()) {
            Ok(Some((_, definition))) => definition.clone(),
            Ok(None) | Err(ObservationError::Field { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        let plan = resolve_observation_plan_for_topology(
            &step,
            &topology.0,
            None,
            None,
            std::slice::from_ref(&definition),
            ObservationLimits::default(),
        )?;
        Ok(Some(Self { plan, definition }))
    }

    /// The saved field this output reads at computed time `index`.
    pub fn field_id(&self, index: usize) -> String {
        saved_field_id(&self.definition, index).expect("bound to a field saved at every time")
    }

    /// How many numbers one saved field holds on `topology`.
    pub fn field_len(&self, topology: &SavedSampleTopology) -> Result<usize, ObservationError> {
        self.storage_shape(topology)
            .map(|shape| shape.iter().product())
    }

    fn storage_shape(
        &self,
        topology: &SavedSampleTopology,
    ) -> Result<Vec<usize>, ObservationError> {
        self.definition
            .storage_shape(self.definition.stored_entities(topology.0.entity_counts()))
            .map_err(|error| ObservationError::Invalid(error.to_string()))
    }

    /// The saved numbers of one time as the field this output reads. Outputs with the same
    /// [`Self::field_id`] read the same one.
    pub fn field(
        &self,
        topology: &SavedSampleTopology,
        values: Vec<f64>,
    ) -> Result<RecoveredFieldCatalog, ObservationError> {
        let invalid = |error: crate::results::field::RecoveredFieldError| {
            ObservationError::Invalid(error.to_string())
        };
        let storage = AnalysisField::host_f64(
            self.definition.field_id(),
            self.definition.layout(),
            self.storage_shape(topology)?,
            values,
        );
        // The observation asks for the value at the end; the caller keeps the time it read.
        let field = RecoveredField::new(
            self.definition.clone(),
            RecoveredFieldSample::Final,
            storage,
        )
        .map_err(invalid)?;
        RecoveredFieldCatalog::new_for_topology(
            topology.0.digest(),
            topology.0.entity_counts(),
            vec![field],
        )
        .map_err(invalid)
    }

    /// This output's value on `field`.
    pub fn evaluate(
        &self,
        topology: &SavedSampleTopology,
        field: &RecoveredFieldCatalog,
    ) -> Result<ObservationResult, ObservationError> {
        evaluate_observations_for_topology(&self.plan, &topology.0, field)?
            .pop()
            .ok_or(ObservationError::Identity(
                "a saved sample gave no value for its output",
            ))
    }
}
