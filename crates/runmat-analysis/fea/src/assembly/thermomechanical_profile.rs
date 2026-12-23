//! Prescribed temperature-delta profile of a thermomechanical assembly: the spatial and
//! material-heterogeneity adjustments and the source implementations they report.

use super::mean;
use crate::FeaThermoMechanicalContext;
use runmat_analysis_core::{AnalysisModel, SourceImplementation};

pub(super) fn apply_thermo_spatial_field(
    context: &FeaThermoMechanicalContext,
    dof_count: usize,
    dof_adjustments: &mut [f64],
) {
    if dof_count == 0 || context.region_temperature_deltas.is_empty() {
        return;
    }
    for (idx, region_delta) in context.region_temperature_deltas.iter().enumerate() {
        let normalized = ((region_delta.temperature_delta_k
            - context.applied_temperature_delta_k.canonical_value())
            / 240.0)
            .clamp(-0.45, 0.45);
        let start =
            ((region_hash(region_delta.region_id()) as usize).wrapping_add(idx * 5)) % dof_count;
        let stride = context
            .region_temperature_deltas
            .len()
            .saturating_add(3)
            .max(2);
        let mut cursor = start;
        for hop in 0..dof_count {
            if hop > 0 && cursor == start {
                break;
            }
            let wave = 1.0 + ((hop + idx) % 7) as f64 * 0.02;
            dof_adjustments[cursor] += normalized * wave;
            cursor = (cursor + stride) % dof_count;
        }
    }
}

pub(super) fn thermomechanical_profile_sources(
    context: &FeaThermoMechanicalContext,
) -> Vec<SourceImplementation> {
    let mut sources = vec![SourceImplementation::PrescribedTemperatureDeltaProfile];
    if !context.region_temperature_deltas.is_empty() {
        sources.push(SourceImplementation::OrdinalRegionTemperatureDistribution);
    }
    sources
}

pub(super) fn apply_thermo_material_heterogeneity(
    model: &AnalysisModel,
    dof_count: usize,
    constitutive_temperature_factor: f64,
    reference_temperature_k: f64,
    applied_temperature_delta_k: f64,
    dof_adjustments: &mut [f64],
) -> f64 {
    if dof_count == 0 || model.material_assignments.is_empty() {
        return 0.0;
    }
    let base_amplitude = (constitutive_temperature_factor.abs() * 0.8).clamp(0.0, 0.15);
    if base_amplitude <= 0.0 {
        return 0.0;
    }
    let assigned_properties = model
        .material_assignments
        .iter()
        .map(|assignment| {
            model
                .materials
                .iter()
                .find(|material| material.material_id == assignment.assigned_material_id)
                .map(|material| {
                    let modulus = material
                        .require_mechanical()
                        .map(|mechanical| mechanical.youngs_modulus_pa.canonical_value())
                        .unwrap_or(1.0e9)
                        .max(1.0);
                    let temperature_response = material
                        .thermal
                        .as_ref()
                        .map(|thermal| {
                            thermal.modulus_temp_coeff_per_k.canonical_value()
                                * (applied_temperature_delta_k
                                    + (reference_temperature_k
                                        - thermal.reference_temperature_k.canonical_value()))
                        })
                        .unwrap_or(constitutive_temperature_factor)
                        .clamp(-0.4, 0.2);
                    (modulus, temperature_response)
                })
                .unwrap_or((1.0e9, constitutive_temperature_factor))
        })
        .collect::<Vec<_>>();
    let mean_modulus = mean(assigned_properties.iter().map(|(modulus, _)| *modulus))
        .unwrap_or(1.0e9)
        .max(1.0);
    let mean_temperature_response = mean(
        assigned_properties
            .iter()
            .map(|(_, temperature_response)| *temperature_response),
    )
    .unwrap_or(constitutive_temperature_factor);
    let mut activity_sum = 0.0_f64;
    for (idx, (assignment, (assigned_modulus, assigned_temperature_response))) in model
        .material_assignments
        .iter()
        .zip(assigned_properties)
        .enumerate()
    {
        let modulus_delta_ratio =
            ((assigned_modulus - mean_modulus) / mean_modulus).clamp(-0.6, 0.6);
        let response_delta =
            (assigned_temperature_response - mean_temperature_response).clamp(-0.35, 0.35);
        let region_phase = ((region_hash(assignment.target_label()) % 11) as f64) / 10.0;
        let activity =
            (0.7 * modulus_delta_ratio.abs() + 0.3 * response_delta.abs()).clamp(0.0, 1.0);
        let signed_bias = base_amplitude
            * (0.45 * modulus_delta_ratio
                + 0.35 * response_delta
                + 0.2 * modulus_delta_ratio.signum() * region_phase);
        let stride = model.material_assignments.len().saturating_add(1).max(2);
        let start = ((region_hash(assignment.target_label()) as usize).wrapping_add(idx * 3))
            % dof_count.max(1);
        let mut cursor = start;
        for hop in 0..dof_count {
            if hop > 0 && cursor == start {
                break;
            }
            let wave = 1.0 + ((hop + idx) % 5) as f64 * 0.03;
            dof_adjustments[cursor] += signed_bias * wave;
            cursor = (cursor + stride) % dof_count.max(1);
        }
        activity_sum += activity;
    }
    for value in dof_adjustments.iter_mut() {
        *value = value.clamp(-0.18, 0.18);
    }
    (activity_sum / model.material_assignments.len() as f64).clamp(0.0, 1.0)
}

fn region_hash(region_id: &str) -> u64 {
    let mut hash = 1469598103934665603_u64;
    for byte in region_id.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(1099511628211_u64);
    }
    hash
}
