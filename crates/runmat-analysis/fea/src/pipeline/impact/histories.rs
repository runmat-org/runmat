//! Per-part and whole-model histories of an impact, in SI units.
use serde::{Deserialize, Serialize};

use super::translate::TranslatedStudy;
use crate::physics::structural::impact::{ImpactSnapshot, ImpactSummary};

/// Histories of an impact run, one entry per output time. Forces and accelerations are means
/// over the output interval that ends at the time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpactHistories {
    pub times_s: Vec<f64>,
    /// Force of the floor on the model, N.
    pub floor_force_n: Vec<[f64; 3]>,
    pub bodies: Vec<ImpactBodyHistory>,
    pub interfaces: Vec<ImpactInterfaceHistory>,
    pub energy: ImpactEnergyHistory,
    pub total_mass_kg: f64,
    /// Mass added to the smallest elements to lengthen the step, kg.
    pub added_mass_kg: f64,
    pub steps: u64,
    pub first_step_s: f64,
    pub smallest_step_s: f64,
    /// Largest energy residual over the run divided by the energy put in.
    pub energy_error: f64,
}

/// Motion and load of one part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpactBodyHistory {
    pub name: String,
    pub mass_kg: f64,
    /// Acceleration of the part's center of mass, m/s2.
    pub acceleration_m_per_s2: Vec<[f64; 3]>,
    /// Net force on the part, N.
    pub force_n: Vec<[f64; 3]>,
}

/// Force that crosses one contact interface or tie, on its primary side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpactInterfaceHistory {
    pub name: String,
    pub force_n: Vec<[f64; 3]>,
}

/// Energy terms, J. Each term is computed on its own; `residual` is what does not balance.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpactEnergyHistory {
    pub kinetic_j: Vec<f64>,
    pub elastic_j: Vec<f64>,
    pub plastic_j: Vec<f64>,
    /// Bulk viscosity and stiffness-proportional damping.
    pub viscous_j: Vec<f64>,
    /// Mass-proportional damping.
    pub damping_j: Vec<f64>,
    /// Energy held in contact and tie springs.
    pub contact_j: Vec<f64>,
    pub friction_j: Vec<f64>,
    /// Work of gravity.
    pub external_j: Vec<f64>,
    pub residual_j: Vec<f64>,
}

pub(super) fn collect(
    study: &TranslatedStudy,
    snapshots: &[ImpactSnapshot],
    summary: &ImpactSummary,
) -> ImpactHistories {
    let points = || snapshots.iter().map(|snapshot| &snapshot.history);
    let energy = |term: fn(&crate::physics::structural::impact::EnergyBalance) -> f64| {
        points().map(|point| term(&point.energy)).collect()
    };
    ImpactHistories {
        times_s: points().map(|point| point.time).collect(),
        floor_force_n: points().map(|point| point.floor_force).collect(),
        bodies: study
            .body_names
            .iter()
            .enumerate()
            .map(|(body, name)| ImpactBodyHistory {
                name: name.clone(),
                mass_kg: summary.body_mass[body],
                acceleration_m_per_s2: points()
                    .map(|point| point.body_acceleration[body])
                    .collect(),
                force_n: points().map(|point| point.body_force[body]).collect(),
            })
            .collect(),
        // Contact between all parts sums to zero over the model; the parts' own loads show it.
        interfaces: study
            .model
            .interfaces
            .iter()
            .enumerate()
            .filter(|(_, interface)| !interface.secondary.is_empty())
            .map(|(index, interface)| ImpactInterfaceHistory {
                name: interface.name.clone(),
                force_n: points().map(|point| point.interface_force[index]).collect(),
            })
            .collect(),
        energy: ImpactEnergyHistory {
            kinetic_j: energy(|e| e.kinetic),
            elastic_j: energy(|e| e.elastic),
            plastic_j: energy(|e| e.plastic),
            viscous_j: energy(|e| e.viscous),
            damping_j: energy(|e| e.damping),
            contact_j: energy(|e| e.contact),
            friction_j: energy(|e| e.friction),
            external_j: energy(|e| e.external),
            residual_j: energy(|e| e.residual),
        },
        total_mass_kg: summary.total_mass,
        added_mass_kg: summary.added_mass,
        steps: summary.steps,
        first_step_s: summary.first_step,
        smallest_step_s: summary.smallest_step,
        energy_error: summary.energy_error,
    }
}
