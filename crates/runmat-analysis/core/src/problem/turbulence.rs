//! Reynolds-averaged turbulence closure of a fluid step and its inlet turbulence.
use serde::{Deserialize, Serialize};

/// The closure model. Laminar flow is the absence of a [`FluidTurbulence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurbulenceModel {
    /// Menter's shear-stress transport k–ω model (2003 form).
    KOmegaSst,
}

/// Length scale ℓ of the turbulence entering at velocity and mass-flow inlets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum InletLengthScale {
    /// ℓ in metres.
    Length { metres: f64 },
    /// ℓ = 0.07 D_h with the authored hydraulic diameter in metres.
    HydraulicDiameter { metres: f64 },
    /// ℓ = 0.07 √(4A/π) from the area A of each inlet authority.
    InletArea,
}

/// Fraction of the hydraulic diameter taken as the inlet turbulence length scale.
pub const LENGTH_SCALE_PER_HYDRAULIC_DIAMETER: f64 = 0.07;

/// Default inlet turbulence intensity.
pub const DEFAULT_INLET_INTENSITY: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FluidTurbulence {
    pub model: TurbulenceModel,
    /// Ratio of the fluctuating to the mean speed at inlets, in (0, 1).
    pub inlet_intensity: f64,
    pub inlet_length_scale: InletLengthScale,
}

impl FluidTurbulence {
    pub fn k_omega_sst() -> Self {
        Self {
            model: TurbulenceModel::KOmegaSst,
            inlet_intensity: DEFAULT_INLET_INTENSITY,
            inlet_length_scale: InletLengthScale::InletArea,
        }
    }

    pub fn is_valid(&self) -> bool {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        self.inlet_intensity > 0.0
            && self.inlet_intensity < 1.0
            && match self.inlet_length_scale {
                InletLengthScale::Length { metres }
                | InletLengthScale::HydraulicDiameter { metres } => positive(metres),
                InletLengthScale::InletArea => true,
            }
    }

    /// ℓ for an inlet of area `area_m2`.
    pub fn length_scale_m(&self, area_m2: f64) -> f64 {
        match self.inlet_length_scale {
            InletLengthScale::Length { metres } => metres,
            InletLengthScale::HydraulicDiameter { metres } => {
                LENGTH_SCALE_PER_HYDRAULIC_DIAMETER * metres
            }
            InletLengthScale::InletArea => {
                LENGTH_SCALE_PER_HYDRAULIC_DIAMETER * (4.0 * area_m2 / std::f64::consts::PI).sqrt()
            }
        }
    }
}
