//! Port-level results of a sweep and their flat encoding for rank transport.
use super::response::{FullWaveSolution, PowerBalance, SolveDiagnostics};
use super::{c64, invalid, problem_port_ids, FullWaveError, FullWaveProblem, WaveModeReport};
use super::{FactorCounts, MethodChoice};

/// Port-level summary of one frequency: what a sweep transports between ranks.
#[derive(Debug, Clone, PartialEq)]
pub struct FullWaveSweepPoint {
    pub frequency_hz: f64,
    pub port_ids: Vec<String>,
    pub s: Vec<Vec<c64>>,
    pub input_impedance_ohm: Vec<c64>,
    /// Power balance per driven port, in port order.
    pub power: Vec<PowerBalance>,
    pub wave_modes: Vec<WaveModeReport>,
    pub diagnostics: SolveDiagnostics,
}

impl FullWaveSolution {
    pub fn summary(&self) -> FullWaveSweepPoint {
        FullWaveSweepPoint {
            frequency_hz: self.frequency_hz,
            port_ids: self.port_ids.clone(),
            s: self.s.clone(),
            input_impedance_ohm: self.input_impedance_ohm.clone(),
            power: self.excitations.iter().map(|e| e.power.clone()).collect(),
            wave_modes: self.wave_modes.clone(),
            diagnostics: self.diagnostics.clone(),
        }
    }
}

const POWER_FIELDS: usize = 13;
const DIAGNOSTIC_FIELDS: usize = 20;
const MODE_FIELDS: usize = 7;

impl FullWaveSweepPoint {
    /// Flat `f64` encoding for rank transport.
    pub fn pack(&self) -> Vec<f64> {
        let n = self.port_ids.len();
        let mut out = vec![self.frequency_hz, n as f64];
        for row in &self.s {
            for value in row {
                out.extend([value.re, value.im]);
            }
        }
        for z in &self.input_impedance_ohm {
            out.extend([z.re, z.im]);
        }
        for p in &self.power {
            out.extend([
                p.source_w,
                p.accepted_w,
                p.pml_absorbed_w,
                p.absorbing_boundary_w,
                p.conductor_loss_w,
                p.volume_loss_w,
                p.port_load_w,
                p.driven_port_internal_w,
                p.poynting_flux_w.unwrap_or(f64::NAN),
                p.relative_balance_error,
                p.relative_discrete_identity_error,
                f64::from(u8::from(p.poynting_flux_w.is_some())),
                p.incident_w,
            ]);
        }
        let d = &self.diagnostics;
        out.extend([
            d.unknowns as f64,
            d.tetrahedra as f64,
            d.threads as f64,
            d.ranks as f64,
            d.assembly_s,
            d.solve_s,
            d.recovery_s,
            d.worst_relative_residual,
            d.iterations as f64,
            d.lanes as f64,
            d.factors.single as f64,
            d.factors.double as f64,
            d.factors.rejected as f64,
            d.factors.replaced_pivots as f64,
            d.factors.rejected_replaced_pivots as f64,
            d.refinement_steps as f64,
        ]);
        out.extend(d.method.pack());
        for m in &self.wave_modes {
            let z = m.impedance_ohm.unwrap_or(c64::new(0.0, 0.0));
            out.extend([
                m.propagation_per_m.re,
                m.propagation_per_m.im,
                m.effective_permittivity.re,
                m.effective_permittivity.im,
                f64::from(u8::from(m.impedance_ohm.is_some())),
                z.re,
                z.im,
            ]);
        }
        out
    }

    /// Decode a point of `problem`, which supplies the port and mode names.
    pub fn unpack(problem: &FullWaveProblem, values: &[f64]) -> Result<Self, FullWaveError> {
        let port_ids = problem_port_ids(problem);
        let n = port_ids.len();
        let modes: usize = problem.wave_ports.iter().map(|p| p.mode_count).sum();
        let expected =
            2 + 2 * n * n + 2 * n + POWER_FIELDS * n + DIAGNOSTIC_FIELDS + MODE_FIELDS * modes;
        if values.len() != expected || values[1] as usize != n {
            return Err(invalid(
                "sweep point encoding does not match the port count",
            ));
        }
        let mut cursor = 2;
        let mut complex = || {
            let z = c64::new(values[cursor], values[cursor + 1]);
            cursor += 2;
            z
        };
        let s = (0..n)
            .map(|_| (0..n).map(|_| complex()).collect())
            .collect();
        let input_impedance_ohm = (0..n).map(|_| complex()).collect();
        let mut cursor = 2 + 2 * n * n + 2 * n;
        let power = (0..n)
            .map(|_| {
                let v = &values[cursor..cursor + POWER_FIELDS];
                cursor += POWER_FIELDS;
                PowerBalance {
                    incident_w: v[12],
                    source_w: v[0],
                    accepted_w: v[1],
                    pml_absorbed_w: v[2],
                    absorbing_boundary_w: v[3],
                    conductor_loss_w: v[4],
                    volume_loss_w: v[5],
                    port_load_w: v[6],
                    driven_port_internal_w: v[7],
                    poynting_flux_w: (v[11] != 0.0).then_some(v[8]),
                    relative_balance_error: v[9],
                    relative_discrete_identity_error: v[10],
                }
            })
            .collect();
        let d = &values[cursor..cursor + DIAGNOSTIC_FIELDS];
        let wave_modes = problem
            .wave_ports
            .iter()
            .flat_map(|p| (1..=p.mode_count).map(move |mode| (p.id.clone(), mode)))
            .zip(values[cursor + DIAGNOSTIC_FIELDS..].chunks_exact(MODE_FIELDS))
            .map(|((port_id, mode), v)| WaveModeReport {
                port_id,
                mode,
                propagation_per_m: c64::new(v[0], v[1]),
                effective_permittivity: c64::new(v[2], v[3]),
                impedance_ohm: (v[4] != 0.0).then_some(c64::new(v[5], v[6])),
            })
            .collect();
        Ok(Self {
            frequency_hz: values[0],
            port_ids,
            s,
            input_impedance_ohm,
            power,
            wave_modes,
            diagnostics: SolveDiagnostics {
                unknowns: d[0] as usize,
                tetrahedra: d[1] as usize,
                threads: d[2] as usize,
                ranks: d[3] as usize,
                assembly_s: d[4],
                solve_s: d[5],
                recovery_s: d[6],
                worst_relative_residual: d[7],
                iterations: d[8] as usize,
                lanes: d[9] as usize,
                factors: FactorCounts {
                    single: d[10] as usize,
                    double: d[11] as usize,
                    rejected: d[12] as usize,
                    replaced_pivots: d[13] as usize,
                    rejected_replaced_pivots: d[14] as usize,
                },
                refinement_steps: d[15] as usize,
                method: MethodChoice::unpack(&d[16..20])
                    .ok_or_else(|| invalid("sweep point encoding names an unknown solver"))?,
            },
        })
    }
}
