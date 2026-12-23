//! Coupling of solved modes to the volume system.
use super::super::assemble::Wave;
use super::super::{c64, WaveModeReport};
use crate::solve::sparse_direct::ComplexEntry;

/// One mode, normalized to unit reciprocity power, on the port's trace unknowns.
pub(crate) struct Mode {
    pub gamma: c64,
    /// ℓ(w_i) = ∫ w_i × h · p̂ dS.
    pub functional: Vec<c64>,
    pub transverse: Vec<c64>,
    pub longitudinal: Vec<c64>,
    pub impedance: Option<c64>,
}

/// Modes of one port at one frequency.
pub(crate) struct PortModes {
    /// System row of each trace unknown.
    pub rows: Vec<usize>,
    pub modes: Vec<Mode>,
    pub reports: Vec<WaveModeReport>,
}

/// Append one unknown V_m per mode after the first `free` unknowns, in port and mode
/// order: rows K E + c Σ ℓ_m V_m = 2c Σ a_m ℓ_m and c ℓ_m·E − c V_m = 0, c = i k0 η0.
/// `drive` lists the (port, mode) driven by each column, `None` for a lumped-port column.
/// Returns the system dimension.
pub(crate) fn append_wave_ports(
    ports: &[PortModes],
    wave: Wave,
    free: usize,
    drive: &[Option<(usize, usize)>],
    entries: &mut Vec<ComplexEntry>,
    columns: &mut Vec<Vec<(f64, f64)>>,
) -> usize {
    let c = wave.i_k0_eta0();
    let dimension = free + ports.iter().map(|p| p.modes.len()).sum::<usize>();
    columns.resize(drive.len(), Vec::new());
    for column in columns.iter_mut() {
        column.resize(dimension, (0.0, 0.0));
    }
    let mut unknown = free;
    for (p, port) in ports.iter().enumerate() {
        for (m, mode) in port.modes.iter().enumerate() {
            let mut push = |row: usize, column: usize, value: c64| {
                entries.push(ComplexEntry {
                    row,
                    column,
                    real: value.re,
                    imaginary: value.im,
                });
            };
            for (&row, l) in port.rows.iter().zip(&mode.functional) {
                push(row, unknown, c * l);
                push(unknown, row, c * l);
            }
            push(unknown, unknown, -c);
            for (column, target) in columns.iter_mut().zip(drive) {
                if *target == Some((p, m)) {
                    for (&row, l) in port.rows.iter().zip(&mode.functional) {
                        let value = 2.0 * c * l;
                        column[row].0 += value.re;
                        column[row].1 += value.im;
                    }
                }
            }
            unknown += 1;
        }
    }
    dimension
}

/// Time-averaged power into the structure through a port with modal voltages `v` = a + b
/// and incident amplitudes `a`: ½ Re Σ V_m I_n* ∫ e_m × h_n* · p̂ dS, I = 2a − V.
pub(crate) fn modal_power(port: &PortModes, v: &[c64], a: &[c64]) -> f64 {
    let mut total = 0.0;
    for (m, e) in port.modes.iter().enumerate() {
        for (n, h) in port.modes.iter().enumerate() {
            let overlap: c64 = e
                .transverse
                .iter()
                .zip(&h.functional)
                .map(|(e, l)| e * l.conj())
                .sum();
            total += 0.5 * (v[m] * (2.0 * a[n] - v[n]).conj() * overlap).re;
        }
    }
    total
}
