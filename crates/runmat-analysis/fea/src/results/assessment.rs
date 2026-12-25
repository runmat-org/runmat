//! Compact, attributed scalar observation inventory for acceptance and later reassessment.
//! Numerical evaluation remains in the observation owner; this projection never reduces fields.
use super::{
    field::RecoveredFieldSample,
    observation::{
        ObservationEntity, ObservationResult, SeriesReductionPayload, SeriesReductionResult,
    },
};
use crate::{adaptation::stress_recovery_difference, FeaRunResult};
use runmat_analysis_core::ObservationId;
use runmat_execution::Digest;
use runmat_meshing_core::SolverMeshArtifact;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScalarObservationEvidence {
    pub observation_id: ObservationId,
    pub value: f64,
    pub source_identity: Digest,
    pub sample: Option<RecoveredFieldSample>,
    pub entity: Option<ObservationEntity>,
    /// The run field the observation reads (for example the element von Mises field of a peak
    /// stress), so a result view can open it. None when the value reads no run field.
    pub source_field_id: Option<String>,
    /// For one value picked from a solid von Mises field, such as its peak: how far the stress of
    /// the element there is from the recovered stress around it, as a fraction of `value`
    /// ([`crate::adaptation::stress_recovery_difference`]). None when that check does not apply
    /// to the observation or the run holds no integration-point stress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_difference: Option<f64>,
    /// Set when the value is read at a point on a joint with a thermal resistance, where the
    /// temperature has two values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_point: Option<JointPoint>,
}

/// The bodies that meet at a point on a joint with a thermal resistance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointPoint {
    /// The bodies whose temperature the value is.
    pub shown: Vec<String>,
    /// The bodies on the other side, whose temperature there differs.
    pub other: Vec<String>,
}

/// Project an already admitted scalar result without reducing or gathering numerical fields.
pub fn scalar_observation_evidence(
    observation: &ObservationResult,
) -> Option<ScalarObservationEvidence> {
    let values = observation.field.as_host_f64()?;
    if observation.value_shape != runmat_analysis_core::ObservationValueShape::Scalar
        || values.len() != 1
        || !values[0].is_finite()
    {
        return None;
    }
    Some(ScalarObservationEvidence {
        observation_id: observation.observation_id.clone(),
        value: values[0],
        source_identity: observation.logical_identity.digest(),
        sample: Some(observation.sample),
        entity: observation.entities.first().cloned(),
        source_field_id: observation.source_field_id.clone(),
        recovery_difference: None,
        joint_point: None,
    })
}

/// [`scalar_observation_inventory`] of a run in memory, with each value picked from a solid von
/// Mises field checked against the recovered stress around it on `mesh`, the mesh the run solved.
pub fn checked_scalar_observation_inventory(
    run: &FeaRunResult,
    mesh: Option<&SolverMeshArtifact>,
) -> Vec<ScalarObservationEvidence> {
    let mut inventory = scalar_observation_inventory(run);
    let Some(mesh) = mesh else {
        return inventory;
    };
    for evidence in &mut inventory {
        if let (Some(source), Some(entity)) = (&evidence.source_field_id, &evidence.entity) {
            evidence.recovery_difference =
                stress_recovery_difference(mesh, &run.fields, source, entity, evidence.value);
        }
    }
    inventory
}

/// One scalar per canonical result; tie attribution chooses the first published canonical location.
/// Histories must be reduced by the observation engine, not by this adapter.
pub fn scalar_observation_inventory(run: &FeaRunResult) -> Vec<ScalarObservationEvidence> {
    let mut inventory = Vec::new();
    for observation in &run.observations {
        inventory.extend(scalar_observation_evidence(observation));
    }
    for series in &run.series_reductions {
        inventory.extend(scalar_series_evidence(series));
    }
    inventory
}

/// Project an already authenticated series result; this does not evaluate its samples.
pub fn scalar_series_evidence(series: &SeriesReductionResult) -> Option<ScalarObservationEvidence> {
    let SeriesReductionPayload::Values { field, extrema } = &series.payload else {
        return None;
    };
    let values = field.as_host_f64()?;
    if values.len() != 1 || !values[0].is_finite() {
        return None;
    }
    let governing = extrema.first();
    Some(ScalarObservationEvidence {
        observation_id: series.observation_id.clone(),
        value: values[0],
        source_identity: series.identity.digest(),
        sample: governing.map(|value| value.source.coordinate),
        entity: governing.and_then(|value| value.entity.clone()),
        // A series reduces an observation history across samples, not one run field.
        source_field_id: None,
        recovery_difference: None,
        joint_point: None,
    })
}
