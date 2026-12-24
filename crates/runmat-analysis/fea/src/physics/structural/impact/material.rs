//! Finite-strain elasticity and rate-dependent J2 plasticity for explicit steps.
//!
//! The elastic response is the decoupled neo-Hookean law of Simo (1988) and Simo and Hughes,
//! *Computational Inelasticity* (1998), chapter 9: Kirchhoff stress
//! `tau = K/2 (J^2 - 1) I + G dev(b)` with `b` the isochoric elastic left Cauchy-Green tensor.
//! It reduces to isotropic Hooke's law at small strain. Plastic flow is a radial return on
//! `dev(b)`. The plastic state is stored as the isochoric plastic metric `Cp^-1` in the
//! reference configuration, so a rigid rotation changes nothing and no incremental
//! deformation gradient is needed. After a return the mean of `b` is solved from
//! `det(b) = 1`, which keeps the stored energy a function of the state.
use super::tensor::{
    contraction, determinant_sym, deviator, push_forward, trace, Mat3, Sym3, IDENTITY_SYM,
};

/// Flow stress as a function of equivalent plastic strain, before any rate factor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Hardening {
    /// `yield_stress + modulus * strain`.
    Linear { yield_stress: f64, modulus: f64 },
    /// `a + b * strain^n` (Johnson and Cook 1983).
    Power { a: f64, b: f64, n: f64 },
}

/// Multiplier of the flow stress at a plastic strain rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateLaw {
    /// Rate independent.
    Independent,
    /// `1 + (rate / reference)^(1 / exponent)` (Cowper and Symonds 1957).
    CowperSymonds { reference: f64, exponent: f64 },
    /// `1 + coefficient * ln(max(rate / reference, 1))` (Johnson and Cook 1983).
    JohnsonCook { coefficient: f64, reference: f64 },
}

/// Johnson-Cook thermal softening with adiabatic heating by plastic work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalSoftening {
    /// Exponent `m` of the homologous temperature.
    pub exponent: f64,
    pub reference_temperature: f64,
    pub melting_temperature: f64,
    /// Density times specific heat, J/(m3 K).
    pub heat_capacity: f64,
    /// Fraction of the plastic work that heats the material.
    pub heat_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowLaw {
    pub hardening: Hardening,
    pub rate: RateLaw,
    pub thermal: Option<ThermalSoftening>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactMaterial {
    pub density: f64,
    pub bulk: f64,
    pub shear: f64,
    pub flow: Option<FlowLaw>,
    /// Rayleigh mass coefficient, 1/s.
    pub mass_damping: f64,
    /// Rayleigh stiffness coefficient, s.
    pub stiffness_damping: f64,
}

impl ImpactMaterial {
    pub fn elastic(density: f64, youngs: f64, poisson: f64) -> Self {
        Self {
            density,
            bulk: youngs / (3.0 * (1.0 - 2.0 * poisson)),
            shear: youngs / (2.0 * (1.0 + poisson)),
            flow: None,
            mass_damping: 0.0,
            stiffness_damping: 0.0,
        }
    }

    /// Dilatational wave speed, m/s.
    pub fn wave_speed(&self) -> f64 {
        ((self.bulk + 4.0 / 3.0 * self.shear) / self.density).sqrt()
    }

    /// Strain at first yield, used to scale the plastic strain that relaxes the pressure split.
    pub(super) fn yield_strain(&self) -> f64 {
        self.flow.map_or(f64::INFINITY, |flow| {
            flow.hardening.stress(0.0) / (3.0 * self.shear)
        })
    }
}

impl Hardening {
    pub(super) fn stress(&self, strain: f64) -> f64 {
        match *self {
            Self::Linear {
                yield_stress,
                modulus,
            } => yield_stress + modulus * strain,
            Self::Power { a, b, n } => a + b * strain.powf(n),
        }
    }
}

impl RateLaw {
    pub(super) fn factor(&self, rate: f64) -> f64 {
        match *self {
            Self::Independent => 1.0,
            Self::CowperSymonds {
                reference,
                exponent,
            } => 1.0 + (rate / reference).powf(exponent.recip()),
            Self::JohnsonCook {
                coefficient,
                reference,
            } => 1.0 + coefficient * (rate / reference).max(1.0).ln(),
        }
    }
}

impl FlowLaw {
    fn softening(&self, heat: f64) -> f64 {
        self.thermal.map_or(1.0, |law| {
            let homologous = heat / (law.melting_temperature - law.reference_temperature);
            1.0 - homologous.clamp(0.0, 1.0).powf(law.exponent)
        })
    }

    /// Flow stress at a plastic strain, plastic strain rate and temperature rise.
    pub fn stress(&self, strain: f64, rate: f64, temperature_rise: f64) -> f64 {
        self.hardening.stress(strain) * self.rate.factor(rate) * self.softening(temperature_rise)
    }

    /// Plastic strain increment that returns the trial equivalent stress to the flow stress:
    /// `trial - 3 G increment = stress(strain + increment, increment / dt)`. The left side falls
    /// and the flow stress does not fall with the increment, so one root lies between zero and
    /// `trial / 3G`; Newton steps outside the bracket fall back to bisection.
    fn increment(&self, trial: f64, three_shear: f64, state: &PlasticState, dt: f64) -> f64 {
        let softening = self.softening(state.temperature_rise);
        let residual = |x: f64| {
            trial
                - three_shear * x
                - self.hardening.stress(state.strain + x) * self.rate.factor(x / dt) * softening
        };
        if residual(0.0) <= 0.0 {
            return 0.0;
        }
        if let (Hardening::Linear { modulus, .. }, RateLaw::Independent) =
            (self.hardening, self.rate)
        {
            return residual(0.0) / (three_shear + modulus * softening);
        }
        let (mut low, mut high) = (0.0, trial / three_shear);
        let tolerance = 1e-12 * trial;
        let mut x = 0.5 * high;
        let mut value = residual(x);
        for _ in 0..80 {
            if value.abs() <= tolerance || high - low <= f64::EPSILON * high {
                break;
            }
            if value > 0.0 {
                low = x;
            } else {
                high = x;
            }
            let step = 1e-6 * (high - low).max(1e-3 * x);
            let slope = (residual(x + step) - value) / step;
            let newton = x - value / slope;
            x = if newton > low && newton < high {
                newton
            } else {
                0.5 * (low + high)
            };
            value = residual(x);
        }
        x
    }
}

/// Plastic history of one integration point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlasticState {
    /// Isochoric inverse plastic metric in the reference configuration.
    pub inverse_metric: Sym3,
    /// Equivalent plastic strain.
    pub strain: f64,
    /// Temperature above the reference temperature, K.
    pub temperature_rise: f64,
    /// Plastic work per reference volume, J/m3.
    pub work: f64,
}

impl Default for PlasticState {
    fn default() -> Self {
        Self {
            inverse_metric: IDENTITY_SYM,
            strain: 0.0,
            temperature_rise: 0.0,
            work: 0.0,
        }
    }
}

/// Mean of `b` that gives `det(deviator + mean I) = 1`, started from the trial mean.
#[inline]
fn unimodular_mean(deviator: &Sym3, trial: f64) -> f64 {
    let half_norm = 0.5 * contraction(deviator);
    let determinant = determinant_sym(deviator);
    let mut mean = trial;
    for _ in 0..12 {
        let value = mean * mean * mean - half_norm * mean + determinant - 1.0;
        let slope = 3.0 * mean * mean - half_norm;
        let step = value / slope;
        mean -= step;
        if step.abs() <= 1e-15 * mean.abs() {
            break;
        }
    }
    mean
}

/// Deviatoric Kirchhoff stress of an elastic point.
#[inline(always)]
pub(super) fn elastic_deviator(shear: f64, isochoric: f64, b: &Sym3) -> Sym3 {
    let (mut s, _) = deviator(b);
    for value in &mut s {
        *value *= shear * isochoric;
    }
    s
}

/// Deviatoric Kirchhoff stress of a plastic point, updating its state over a step `dt`.
/// `inverse` and `jacobian` are those of `deformation`.
pub(super) fn plastic_deviator(
    shear: f64,
    flow: &FlowLaw,
    state: &mut PlasticState,
    deformation: &Mat3,
    inverse: &Mat3,
    jacobian: f64,
    dt: f64,
) -> Sym3 {
    let root = jacobian.cbrt();
    let isochoric = (root * root).recip();
    let mut b = push_forward(deformation, &state.inverse_metric);
    for value in &mut b {
        *value *= isochoric;
    }
    let (mut s, mean) = deviator(&b);
    for value in &mut s {
        *value *= shear;
    }
    let trial = (1.5 * contraction(&s)).sqrt();
    let increment = flow.increment(trial, 3.0 * shear * mean, state, dt);
    if increment <= 0.0 {
        return s;
    }
    let stress = trial - 3.0 * shear * mean * increment;
    let ratio = stress / trial;
    let mut elastic = s;
    for (value, stress) in elastic.iter_mut().zip(&mut s) {
        *stress *= ratio;
        *value = *stress / shear;
    }
    let mean = unimodular_mean(&elastic, mean);
    for value in &mut elastic[..3] {
        *value += mean;
    }
    // Cp^-1 = J^(2/3) F^-1 b F^-T.
    let mut metric = push_forward(inverse, &elastic);
    for value in &mut metric {
        *value *= root * root;
    }
    state.inverse_metric = metric;
    state.strain += increment;
    let work = stress * increment;
    state.work += work;
    if let Some(thermal) = flow.thermal {
        state.temperature_rise += thermal.heat_fraction * work / thermal.heat_capacity;
    }
    s
}

/// Kirchhoff pressure-like term `J U'(J) = K/2 (J^2 - 1)` divided by `J`: the Cauchy mean stress.
#[inline(always)]
pub(super) fn mean_stress(bulk: f64, jacobian: f64) -> f64 {
    0.5 * bulk * (jacobian - jacobian.recip())
}

/// Volumetric stored energy per reference volume.
pub(super) fn volumetric_energy(bulk: f64, jacobian: f64) -> f64 {
    // (J^2 - 1)/2 - ln J, written so it stays accurate near J = 1.
    let e = jacobian - 1.0;
    0.5 * bulk * (e + 0.5 * e * e - e.ln_1p())
}

/// Isochoric stored energy per reference volume of the elastic state `b`.
pub(super) fn isochoric_energy(shear: f64, b: &Sym3) -> f64 {
    0.5 * shear * (trace(b) - 3.0)
}
