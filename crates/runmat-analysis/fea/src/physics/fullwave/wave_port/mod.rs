//! Modal wave ports on planar faces of the mesh boundary.
//!
//! The guide continues beyond the face with its cross-section unchanged. On the face the
//! field is a sum of the guide's modes. With p̂ the inward normal, a mode that travels
//! along p̂ is (e + p̂ e_z) exp(−γz), and
//!
//! E_t = Σ (a_m + b_m) e_m,   H_t = Σ (a_m − b_m) h_m,   ∫ e_m × h_n · p̂ dS = δ_mn.
//!
//! The last relation is the reciprocity (unconjugated) orthogonality, normalized to one.
//! For a propagating mode of a lossless guide |a_m|²/2 is the incident power. Let
//! ℓ_m(w) = ∫ w × h_m · p̂ dS and V_m = a_m + b_m = ℓ_m(E). The boundary term of the weak
//! form is then −i k0 η0 Σ (2a_m − V_m) ℓ_m(w) (Jin, *The Finite Element Method in
//! Electromagnetics*, 3rd ed., §9.3). Each V_m stays in the system as one extra unknown,
//! which keeps the matrix sparse and complex symmetric.
//!
//! Every mode kept in `mode_count` is matched exactly. The modes left out see a magnetic
//! wall, so all propagating modes must be kept; the solver rejects a port that leaves one
//! out. Evanescent modes that are left out are reflected, which matters only when a
//! discontinuity is so close that they have not decayed at the port.
mod face;
mod impedance;
mod modes;
mod operator;
#[cfg(test)]
mod tests;

pub(super) use modes::solve_port_modes;
pub(super) use operator::{append_wave_ports, modal_power, PortModes};

use super::{c64, invalid, FullWaveError, FullWaveProblem};

/// Definition of the characteristic impedance of a wave-port mode. Impedance is not
/// unique unless the mode is TEM, so results state which one was used.
#[derive(Debug, Clone, PartialEq)]
pub enum WaveImpedance {
    /// Z = V²/P with V = −∫ E·dl along the polyline, listed from the negative to the
    /// positive terminal.
    PowerVoltage(Vec<[f64; 3]>),
    /// Z = P/I² with I = ∮ H·dl around the closed polygon (the last point joins the
    /// first). The current is positive into the structure by the right-hand rule.
    PowerCurrent(Vec<[f64; 3]>),
}

/// A port on a planar set of boundary triangles.
#[derive(Debug, Clone, PartialEq)]
pub struct WavePort {
    pub id: String,
    pub triangles: Vec<[usize; 3]>,
    /// Modes matched at the port, in order of decreasing phase constant. Must include
    /// every propagating mode.
    pub mode_count: usize,
    /// The first modes that count as ports of the S-matrix, at most `mode_count`.
    pub driven_modes: usize,
    /// Distance from the face into the structure at which S-parameters are referenced.
    pub deembed_m: f64,
    pub impedance: Option<WaveImpedance>,
    /// As for `LumpedPort`: the modelled impedance over the full one when symmetry planes
    /// cut the port. It scales the reported impedance only.
    pub symmetry_impedance_factor: f64,
}

impl WavePort {
    /// A single-mode port referenced at its own face.
    pub fn dominant(id: impl Into<String>, triangles: Vec<[usize; 3]>) -> Self {
        Self {
            id: id.into(),
            triangles,
            mode_count: 1,
            driven_modes: 1,
            deembed_m: 0.0,
            impedance: None,
            symmetry_impedance_factor: 1.0,
        }
    }

    /// Names of the S-matrix ports this face contributes.
    pub(super) fn port_ids(&self) -> Vec<String> {
        if self.driven_modes == 1 {
            vec![self.id.clone()]
        } else {
            (1..=self.driven_modes)
                .map(|mode| format!("{}:{mode}", self.id))
                .collect()
        }
    }

    fn validate(&self) -> Result<(), FullWaveError> {
        if self.triangles.is_empty()
            || self.driven_modes == 0
            || self.driven_modes > self.mode_count
            || !self.deembed_m.is_finite()
            || !(self.symmetry_impedance_factor.is_finite() && self.symmetry_impedance_factor > 0.0)
        {
            return Err(invalid(format!(
                "wave port {} needs triangles, 1 <= driven_modes <= mode_count, a finite reference distance and a positive symmetry factor",
                self.id
            )));
        }
        Ok(())
    }
}

/// One mode of a wave port at the solved frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveModeReport {
    pub port_id: String,
    /// 1-based position in order of decreasing phase constant.
    pub mode: usize,
    /// γ = α + iβ, 1/m.
    pub propagation_per_m: c64,
    /// −(γ/k0)²: the effective relative permittivity of a propagating mode.
    pub effective_permittivity: c64,
    /// Full-port characteristic impedance by the port's `WaveImpedance` definition.
    pub impedance_ohm: Option<c64>,
}

/// Solve the modes of every wave port of the problem.
pub(super) fn solve_all_ports(
    problem: &FullWaveProblem,
    space: &super::space::WaveSpace,
    wave: super::assemble::Wave,
) -> Result<Vec<PortModes>, FullWaveError> {
    problem
        .wave_ports
        .iter()
        .map(|port| {
            port.validate()?;
            solve_port_modes(problem, space, wave, port)
        })
        .collect()
}
