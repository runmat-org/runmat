//! The headline numbers of a drop or impact: what each part and the floor went through.
use crate::presentation::StreamStyles;
use runmat_analysis_core::STANDARD_GRAVITY_M_PER_S2;
use runmat_analysis_fea::pipeline::impact::ImpactHistories;
use serde::Serialize;

/// Peaks of the output-interval means, in the direction they point.
#[derive(Serialize)]
pub(super) struct ImpactRunSummary {
    peak_floor_force_n: f64,
    peak_floor_force_time_s: f64,
    parts: Vec<ImpactPartSummary>,
    interfaces: Vec<ImpactInterfaceSummary>,
    plastic_energy_j: f64,
    /// Largest energy residual over the run divided by the energy put in.
    energy_error: f64,
    added_mass_kg: f64,
    total_mass_kg: f64,
    time_steps: u64,
    first_time_step_s: f64,
}

#[derive(Serialize)]
struct ImpactPartSummary {
    name: String,
    mass_kg: f64,
    peak_acceleration_g: f64,
    peak_force_n: f64,
}

#[derive(Serialize)]
struct ImpactInterfaceSummary {
    name: String,
    peak_force_n: f64,
}

/// Index and size of the largest vector.
fn peak(vectors: &[[f64; 3]]) -> (usize, f64) {
    vectors
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .enumerate()
        .fold(
            (0, 0.0),
            |best, (index, size)| {
                if size > best.1 {
                    (index, size)
                } else {
                    best
                }
            },
        )
}

impl From<&ImpactHistories> for ImpactRunSummary {
    fn from(histories: &ImpactHistories) -> Self {
        let (at, floor) = peak(&histories.floor_force_n);
        Self {
            peak_floor_force_n: floor,
            peak_floor_force_time_s: histories.times_s.get(at).copied().unwrap_or_default(),
            parts: histories
                .bodies
                .iter()
                .map(|body| ImpactPartSummary {
                    name: body.name.clone(),
                    mass_kg: body.mass_kg,
                    peak_acceleration_g: peak(&body.acceleration_m_per_s2).1
                        / STANDARD_GRAVITY_M_PER_S2,
                    peak_force_n: peak(&body.force_n).1,
                })
                .collect(),
            interfaces: histories
                .interfaces
                .iter()
                .map(|interface| ImpactInterfaceSummary {
                    name: interface.name.clone(),
                    peak_force_n: peak(&interface.force_n).1,
                })
                .collect(),
            plastic_energy_j: histories.energy.plastic_j.last().copied().unwrap_or(0.0),
            energy_error: histories.energy_error,
            added_mass_kg: histories.added_mass_kg,
            total_mass_kg: histories.total_mass_kg,
            time_steps: histories.steps,
            first_time_step_s: histories.first_step_s,
        }
    }
}

impl ImpactRunSummary {
    pub(super) fn print(&self, styles: &StreamStyles) {
        println!(
            "  {} peak {:.0} N at {:.3} ms",
            styles.label("floor force:"),
            self.peak_floor_force_n,
            1e3 * self.peak_floor_force_time_s
        );
        for part in &self.parts {
            println!(
                "  {} peak acceleration {:.0} g, peak net force {:.0} N, mass {:.1} g",
                styles.label(format!("part {}:", part.name)),
                part.peak_acceleration_g,
                part.peak_force_n,
                1e3 * part.mass_kg
            );
        }
        for interface in &self.interfaces {
            println!(
                "  {} peak force {:.0} N",
                styles.label(format!("interface {}:", interface.name)),
                interface.peak_force_n
            );
        }
        println!(
            "  {} plastic {:.4} J, residual {:.2} % of the energy put in",
            styles.label("energy:"),
            self.plastic_energy_j,
            100.0 * self.energy_error
        );
        println!(
            "  {} {} of {:.2e} s, added mass {:.2} %",
            styles.label("time steps:"),
            self.time_steps,
            self.first_time_step_s,
            100.0 * self.added_mass_kg / self.total_mass_kg
        );
    }
}
