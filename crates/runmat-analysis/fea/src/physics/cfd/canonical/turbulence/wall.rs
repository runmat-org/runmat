//! Automatic wall treatment: the friction velocity, wall shear stress, near-wall ω and
//! near-wall production from the first cell's tangential speed, for that cell anywhere from the
//! viscous sublayer to the log layer.
//!
//! Viscous sublayer: U⁺ = y⁺, so u_τ,vis = √(νU/y). Log layer: U⁺ = ln(E y⁺)/κ. The two friction
//! velocities blend as u_τ = (u_τ,vis⁴ + u_τ,log⁴)^¼, which follows the sublayer for y⁺ below
//! about 5 and the log law above about 30. The near-wall ω blends ω_vis = 6ν/(β₁y²) and
//! ω_log = u_τ/(√β* κ y) as √(ω_vis² + ω_log²) (Menter and Esch, 2001).

/// von Kármán constant.
pub(super) const KAPPA: f64 = 0.41;
/// Log-law intercept constant E (U⁺ = ln(E y⁺)/κ, B = ln(E)/κ = 5.56).
pub(super) const LOG_E: f64 = 9.793;

/// The wall state of one wall face's owner cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct WallState {
    pub friction_velocity: f64,
    pub y_plus: f64,
    /// Wall shear stress magnitude, Pa.
    pub shear_stress: f64,
    /// ω imposed on the wall cell.
    pub omega: f64,
    /// Log-layer production τ_w u_τ/(κy) in the wall cell, W/m³.
    pub log_production: f64,
    /// Weight of the log-layer production: 0 for y⁺ ≤ 5, 1 for y⁺ ≥ 30, linear between. The
    /// rest of the cell's production comes from its resolved strain rate.
    pub log_weight: f64,
}

/// Friction velocity of the log law at tangential speed `speed`, distance `y`, kinematic
/// viscosity `nu`: the root of κU/u_τ = ln(E y u_τ/ν). The residual falls monotonically in u_τ,
/// so the root is unique; it is bisected in log space. `None` where the root lies where the log
/// law does not apply (E y⁺ ≤ e, inside the viscous sublayer).
fn log_friction_velocity(speed: f64, y: f64, nu: f64) -> Option<f64> {
    if speed <= 0.0 || speed.is_nan() {
        return None;
    }
    let residual = |u: f64| KAPPA * speed / u - (LOG_E * y * u / nu).ln();
    // At the edge of validity, E y u/ν = e.
    let edge = std::f64::consts::E * nu / (LOG_E * y);
    if residual(edge) <= 0.0 {
        return None;
    }
    let (mut low, mut high) = (edge, edge.max(speed));
    while residual(high) > 0.0 {
        high *= 2.0;
    }
    for _ in 0..200 {
        let mid = (low * high).sqrt();
        if residual(mid) > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
        if high - low <= 1e-14 * high {
            break;
        }
    }
    Some((low * high).sqrt())
}

/// The wall state at tangential speed `speed` (relative to the wall), first-cell distance `y`.
pub(super) fn state(
    speed: f64,
    y: f64,
    density: f64,
    nu: f64,
    beta_1: f64,
    beta_star: f64,
) -> WallState {
    let viscous = (nu * speed / y).sqrt();
    let log = log_friction_velocity(speed, y, nu).unwrap_or(0.0);
    let friction_velocity = (viscous.powi(4) + log.powi(4)).powf(0.25);
    let y_plus = y * friction_velocity / nu;
    let omega_viscous = 6.0 * nu / (beta_1 * y * y);
    let omega_log = friction_velocity / (beta_star.sqrt() * KAPPA * y);
    let shear_stress = density * friction_velocity * friction_velocity;
    WallState {
        friction_velocity,
        y_plus,
        shear_stress,
        omega: omega_viscous.hypot(omega_log),
        log_production: shear_stress * friction_velocity / (KAPPA * y),
        log_weight: ((y_plus - 5.0) / 25.0).clamp(0.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B1: f64 = 0.075;
    const BS: f64 = 0.09;

    #[test]
    fn sublayer_and_log_layer_limits() {
        let nu = 1e-6;
        // Sublayer: U = u_τ² y/ν exactly; at y⁺ = 1 the blend is within 1 % of it.
        let (u_tau, y) = (0.05, 2e-5);
        let speed = u_tau * u_tau * y / nu;
        let s = state(speed, y, 1000.0, nu, B1, BS);
        assert!((s.y_plus - 1.0).abs() < 0.01, "{s:?}");
        assert!((s.omega / (6.0 * nu / (B1 * y * y)) - 1.0).abs() < 0.01);
        // Log layer: at y⁺ = 100 the blend is within 1 % of the log law.
        let y = 100.0 * nu / u_tau;
        let speed = u_tau * (LOG_E * 100.0).ln() / KAPPA;
        let s = state(speed, y, 1000.0, nu, B1, BS);
        assert!((s.friction_velocity / u_tau - 1.0).abs() < 0.01, "{s:?}");
        assert_eq!(s.log_weight, 1.0);
        assert!((s.log_production / (1000.0 * u_tau.powi(3) / (KAPPA * y)) - 1.0).abs() < 0.03);
        // Monotone in speed: more speed, more shear.
        let faster = state(2.0 * speed, y, 1000.0, nu, B1, BS);
        assert!(faster.shear_stress > s.shear_stress);
    }
}
