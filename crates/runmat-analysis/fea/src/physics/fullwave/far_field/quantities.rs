//! Scalar antenna quantities derived from far-zone field components.
use super::super::c64;
use serde::{Deserialize, Serialize};

/// Powers and efficiencies of the full structure for one driven port.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AntennaPowers {
    /// |a|²/2 at the driven port.
    pub incident_w: f64,
    /// Power accepted at the driven port's terminals, P_inc (1 − |S_jj|²).
    pub accepted_w: f64,
    /// Radiation intensity integrated over the sphere (over the half space with a ground).
    pub radiated_w: f64,
    /// Radiated power from the near field: PML and absorbing-boundary absorption.
    pub absorbed_by_open_boundary_w: f64,
    /// radiated / accepted. Loss includes power delivered to the other ports' loads.
    pub radiation_efficiency: f64,
    /// radiated / incident.
    pub total_efficiency: f64,
}

/// Polarization ellipse of one far-zone direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Polarization {
    /// Major over minor axis, ≥ 1; infinite for linear polarization.
    pub axial_ratio: f64,
    /// Angle of the major axis from θ̂ toward φ̂, in (−π/2, π/2].
    pub tilt_rad: f64,
    /// Right-handed in the IEEE sense, for a wave that travels outward.
    pub right_handed: bool,
}

/// Axial ratio, tilt and sense from the phasors E_θ and E_φ (exp(+iωt)).
pub fn axial_ratio_and_tilt(e_theta: c64, e_phi: c64) -> Polarization {
    // Circular components: with θ̂ × φ̂ = r̂ and exp(+iωt), E_R = (E_θ + iE_φ)/√2 is
    // right-handed and E_L = (E_θ − iE_φ)/√2 is left-handed.
    let i = c64::new(0.0, 1.0);
    let right = (e_theta + i * e_phi).norm();
    let left = (e_theta - i * e_phi).norm();
    let minor = (right - left).abs();
    let axial_ratio = if minor == 0.0 {
        f64::INFINITY
    } else {
        (right + left) / minor
    };
    let tilt_rad =
        0.5 * (2.0 * (e_theta * e_phi.conj()).re).atan2(e_theta.norm_sqr() - e_phi.norm_sqr());
    Polarization {
        axial_ratio,
        tilt_rad,
        right_handed: right > left,
    }
}

/// Ludwig's third definition: (co-polar, cross-polar) components for a reference
/// polarization at azimuth `reference_phi` (Ludwig, IEEE TAP 21(1), 1973).
pub fn ludwig3(e_theta: c64, e_phi: c64, phi: f64, reference_phi: f64) -> (c64, c64) {
    let (s, c) = (phi - reference_phi).sin_cos();
    (e_theta * c - e_phi * s, e_theta * s + e_phi * c)
}

/// Envelope correlation of ports `a` and `b` from S-parameters. It holds for lossless
/// antennas in an isotropic scattering environment; `None` when a port radiates nothing.
pub fn envelope_correlation_from_s(s: &[Vec<c64>], a: usize, b: usize) -> Option<f64> {
    let ports = 0..s.len();
    let cross: c64 = ports.clone().map(|k| s[k][a].conj() * s[k][b]).sum();
    let radiated = |p: usize| 1.0 - ports.clone().map(|k| s[k][p].norm_sqr()).sum::<f64>();
    let denominator = radiated(a) * radiated(b);
    (radiated(a) > 0.0 && radiated(b) > 0.0).then(|| cross.norm_sqr() / denominator)
}
