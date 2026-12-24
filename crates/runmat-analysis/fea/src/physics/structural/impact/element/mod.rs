//! Element kernels of the explicit solver.
//!
//! Every kernel evaluates internal force from the current coordinates and the element's own
//! plastic state, so elements are independent and run on any thread. Forces are written to an
//! element buffer; the integrator sums them at nodes in a fixed order.
mod frequency;
pub(super) mod linear;
pub(super) mod quadratic;

pub(super) use frequency::largest_frequency;

use super::material::{ImpactMaterial, PlasticState};
use super::tensor::{Mat3, Sym3};

/// Linear and quadratic coefficients of bulk viscosity (von Neumann and Richtmyer 1950, with
/// the linear term of Landshoff 1955) at the values common to explicit codes.
pub(super) const LINEAR_VISCOSITY: f64 = 0.06;
pub(super) const QUADRATIC_VISCOSITY: f64 = 1.2;

/// Smallest share of the bulk response that stays pointwise after the whole element flows.
pub(super) const MINIMUM_POINT_PRESSURE: f64 = 0.05;

/// Share of the pressure evaluated point by point. The rest uses the element (or nodal) mean
/// volume change, which cannot lock in isochoric flow. An element keeps the full point pressure
/// until its least-strained point yields, so a wall one element thick bends correctly; the
/// share then falls as plastic strain grows and never rises again.
#[inline]
pub(super) fn point_pressure_share(yield_strain: f64, states: &[PlasticState]) -> f64 {
    let least = states
        .iter()
        .map(|state| state.strain)
        .fold(f64::INFINITY, f64::min);
    if least <= 0.0 || !least.is_finite() {
        return 1.0;
    }
    (1.0 + least / yield_strain)
        .recip()
        .max(MINIMUM_POINT_PRESSURE)
}

/// Per-element values that follow the element through the run.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ElementHistory {
    /// Mean volume ratio at the last force evaluation.
    pub volume_ratio: f64,
    /// Largest natural circular frequency at the last evaluation, with mass scaling applied.
    pub frequency: f64,
    /// Largest squared inverse stretch at that evaluation.
    pub stretch: f64,
    /// Share of the pressure evaluated point by point.
    pub point_share: f64,
}

/// The material of one element with what the run has done to it so far.
pub(super) struct ElementCondition<'a, P> {
    pub material: &'a ImpactMaterial,
    pub plastic: P,
    pub history: &'a mut ElementHistory,
}

/// What one element adds to the step's sums and limits.
#[derive(Debug, Clone, Copy)]
pub(super) struct ElementOutcome {
    /// Energy dissipated over the step by bulk viscosity, stiffness damping and the falling
    /// point pressure share, J.
    pub viscous_work: f64,
    /// Damping ratio at the element's highest frequency.
    pub damping_ratio: f64,
    /// Upper bound of the largest squared inverse stretch over the points.
    pub stretch: f64,
    /// Smallest volume ratio over the points; the element is inverted when not positive.
    pub least_volume_ratio: f64,
}

/// Bulk-viscosity mean Cauchy stress, its damping ratio and the volumetric strain rate.
/// `length` is the distance a dilatational wave covers in half the element's highest period
/// over pi, `2 c / omega`.
#[inline(always)]
pub(super) fn bulk_viscosity(
    material: &ImpactMaterial,
    history: &ElementHistory,
    ratio: f64,
    dt: f64,
) -> (f64, f64) {
    if dt <= 0.0 {
        return (0.0, LINEAR_VISCOSITY);
    }
    let speed = material.wave_speed();
    let length = 2.0 * speed / history.frequency;
    let rate = (ratio - history.volume_ratio) / (dt * ratio);
    let density = material.density / ratio;
    let compression = rate.min(0.0);
    let quadratic = QUADRATIC_VISCOSITY * QUADRATIC_VISCOSITY * length;
    let stress = density
        * length
        * (LINEAR_VISCOSITY * speed * rate - quadratic * compression * compression);
    (stress, LINEAR_VISCOSITY - quadratic / speed * compression)
}

/// Element-mean stress, strain and stored energy, evaluated without advancing the state.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ElementRecovery {
    /// Volume-averaged Cauchy stress, Pa.
    pub stress: Sym3,
    /// Volume-averaged Green-Lagrange strain (tensor shear).
    pub strain: Sym3,
    pub plastic_strain: f64,
    /// Stored energy, J.
    pub elastic_energy: f64,
    /// Work spent on plastic flow, J.
    pub plastic_work: f64,
}

/// Green-Lagrange strain of a deformation gradient, accurate near the identity.
#[inline]
pub(super) fn green_lagrange(f: &Mat3) -> Sym3 {
    let mut h = *f;
    for (axis, row) in h.iter_mut().enumerate() {
        row[axis] -= 1.0;
    }
    let entry = |i: usize, j: usize| {
        0.5 * (h[i][j] + h[j][i] + h[0][i] * h[0][j] + h[1][i] * h[1][j] + h[2][i] * h[2][j])
    };
    [
        entry(0, 0),
        entry(1, 1),
        entry(2, 2),
        entry(1, 2),
        entry(0, 2),
        entry(0, 1),
    ]
}
