//! Fields the histories of a transient step read beyond the ones every accepted state keeps.
//!
//! Displacement, motion, element strain, stress and strain energy density are kept at every
//! accepted time for the result itself. Any other field of the transient inventory is recovered
//! and held only at the times a history samples it.
use runmat_analysis_core::{
    AnalysisField, FieldLocation, ObservationQuantity, ObservationRequest, ProcedureStep,
    SamplingPolicy,
};

use crate::{
    contracts::{FeaRunError, FEA_FIELD_STRUCTURAL_REACTION_FORCE, FEA_FIELD_STRUCTURAL_VON_MISES},
    results::{
        field::{
            RecoveredFieldDefinition, RecoveredFieldDerivation, RecoveredFieldEntityDomain,
            RecoveredFieldSample,
        },
        observation::{bind_request_field, sample_matches_policy, ObservationError},
    },
};

struct RequestedHistoryField {
    definition: RecoveredFieldDefinition,
    samplings: Vec<SamplingPolicy>,
}

impl RequestedHistoryField {
    fn sampled_at(&self, time_s: f64) -> Result<bool, ObservationError> {
        for sampling in &self.samplings {
            if sample_matches_policy(sampling, RecoveredFieldSample::TimeSeconds(time_s))? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Recovered only with the integration-point tensors of the state.
    fn needs_complete_recovery(&self) -> bool {
        self.definition.derivation() != RecoveredFieldDerivation::Native
            || self.definition.location() == FieldLocation::IntegrationPoint
    }

    /// Solved with the motion rather than recovered from the deformation.
    fn is_reaction(&self) -> bool {
        self.definition.field_id() == FEA_FIELD_STRUCTURAL_REACTION_FORCE
    }

    /// Held for the result at every accepted time, so a history borrows it.
    fn is_result_snapshot(&self) -> bool {
        matches!(
            self.definition.field_id(),
            FEA_FIELD_STRUCTURAL_VON_MISES | FEA_FIELD_STRUCTURAL_REACTION_FORCE
        )
    }
}

/// The fields `finish_transient_run` always offers its histories.
fn is_standing_history_source(definition: &RecoveredFieldDefinition) -> bool {
    use ObservationQuantity as Q;
    definition.derivation() == RecoveredFieldDerivation::Native
        && match definition.location() {
            FieldLocation::Node => matches!(
                definition.quantity(),
                Q::Displacement | Q::Velocity | Q::Acceleration | Q::Rotation
            ),
            FieldLocation::Element => matches!(
                definition.quantity(),
                Q::Strain | Q::Stress | Q::StrainEnergy
            ),
            FieldLocation::Connector => true,
            _ => false,
        }
}

pub(crate) struct RequestedHistoryFields {
    fields: Vec<RequestedHistoryField>,
}

impl RequestedHistoryFields {
    /// A history that binds no field of the inventory adds nothing here; resolving the
    /// histories reports it.
    pub(crate) fn for_step(step: &ProcedureStep) -> Result<Self, FeaRunError> {
        let inventory = super::transient_field_definition_inventory()
            .map_err(|error| FeaRunError::Observation(error.to_string()))?;
        let mut fields: Vec<RequestedHistoryField> = Vec::new();
        for request in &step.observations {
            if !matches!(request, ObservationRequest::History(_)) {
                continue;
            }
            let Ok(Some((spec, definition))) = bind_request_field(step, request, inventory.iter())
            else {
                continue;
            };
            if is_standing_history_source(definition) {
                continue;
            }
            match fields
                .iter_mut()
                .find(|field| field.definition.identity() == definition.identity())
            {
                Some(field) => field.samplings.push(spec.sampling.clone()),
                None => fields.push(RequestedHistoryField {
                    definition: definition.clone(),
                    samplings: vec![spec.sampling.clone()],
                }),
            }
        }
        Ok(Self { fields })
    }

    pub(super) fn needs_complete_recovery_at(&self, time_s: f64) -> Result<bool, FeaRunError> {
        for field in &self.fields {
            if field.needs_complete_recovery() && field.sampled_at(time_s).map_err(error)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Recovery the requested fields add to a run that accepts `times_s`.
    pub(crate) fn demand(
        &self,
        times_s: impl Iterator<Item = f64>,
    ) -> Result<RequestedHistoryDemand, FeaRunError> {
        let mut demand = RequestedHistoryDemand::default();
        for time_s in times_s {
            demand.complete_recoveries += u64::from(self.needs_complete_recovery_at(time_s)?);
            for field in self
                .fields
                .iter()
                .filter(|field| !field.is_result_snapshot())
            {
                if field.sampled_at(time_s).map_err(error)? {
                    let components = field
                        .definition
                        .value_shape()
                        .component_count()
                        .unwrap_or(1);
                    let points = match field.definition.entity_domain() {
                        RecoveredFieldEntityDomain::VolumeIntegrationPoints => 4,
                        _ => 1,
                    };
                    demand.held_values_per_entity += components as u64 * points;
                    demand.held_fields += 1;
                }
            }
        }
        Ok(demand)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct RequestedHistoryDemand {
    /// Accepted times recovered with integration-point tensors and node averages.
    pub complete_recoveries: u64,
    /// Values held per node or element, summed over fields and sampled times.
    pub held_values_per_entity: u64,
    pub held_fields: u64,
}

/// One requested field over the accepted times; `None` where no history samples it.
pub(super) struct RequestedHistorySnapshots {
    pub definition: RecoveredFieldDefinition,
    /// The model has no such field: a history sampled a state that does not hold it.
    pub absent: bool,
    pub snapshots: Vec<Option<AnalysisField>>,
}

impl RequestedHistoryFields {
    pub(super) fn snapshots(&self, times: usize) -> Vec<RequestedHistorySnapshots> {
        self.fields
            .iter()
            .map(|field| RequestedHistorySnapshots {
                definition: field.definition.clone(),
                absent: false,
                snapshots: Vec::with_capacity(times),
            })
            .collect()
    }

    /// Keep what the histories sample at `time_s` from the fields recovered there.
    pub(super) fn hold(
        &self,
        time_s: f64,
        recovered: &[AnalysisField],
        held: &mut [RequestedHistorySnapshots],
    ) -> Result<(), FeaRunError> {
        for (field, history) in self.fields.iter().zip(held) {
            let snapshot = if field.sampled_at(time_s).map_err(error)? {
                let found = recovered.iter().find(|candidate| {
                    candidate.field_id == field.definition.field_id() && !candidate.is_empty()
                });
                history.absent |= found.is_none() && !field.is_reaction();
                found.filter(|_| !field.is_result_snapshot()).cloned()
            } else {
                None
            };
            history.snapshots.push(snapshot);
        }
        Ok(())
    }
}

fn error(error: ObservationError) -> FeaRunError {
    FeaRunError::Observation(error.to_string())
}
