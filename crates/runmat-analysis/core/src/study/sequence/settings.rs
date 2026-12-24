//! Procedure-specific settings of a sequence step and the step accessors that read them.

use serde::{Deserialize, Serialize};

use super::ProcedureStep;

/// Procedure-specific analysis inputs that are neither an independent domain nor an execution
/// policy. Keeping this union closed prevents procedure controls from degrading into string-keyed
/// solver options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcedureSettings {
    None,
    StructuralRandomResponse(StructuralRandomResponseSettings),
    StructuralNonlinear(StructuralNonlinearSettings),
    /// Static-correction (residual) vectors a structural modal extraction appends to its basis.
    StructuralModalBasis(StructuralModalBasisSettings),
    /// Enrichment of the reduced space a modal-reduced frequency sweep solves in.
    StructuralModalFrequency(StructuralModalFrequencySettings),
    /// A fluid step's turbulence closure (laminar when the step has no settings).
    Fluid(FluidSettings),
    /// How a structural impact starts and what its parts may touch.
    StructuralImpact(StructuralImpactSettings),
}

/// Inputs of a `structural impact` step beside its time range.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralImpactSettings {
    /// A fall onto a rigid floor; without it the model moves by its initial velocities alone.
    pub drop: Option<ImpactDrop>,
    /// Friction coefficient of contact between any two parts. Without it, only the model's
    /// contact interfaces act between parts.
    pub part_contact_friction: Option<f64>,
    /// Largest mass that may be added to the smallest elements to lengthen the time step, as a
    /// fraction of the model's mass.
    pub added_mass_limit: f64,
}

/// A drop: the model meets a rigid floor at time zero.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpactDrop {
    /// Speed at the instant of touch, m/s.
    pub speed_m_per_s: f64,
    /// Unit vector, in model coordinates, along which the model falls. The floor is the plane
    /// normal to it through the model's lowest point.
    pub down: [f64; 3],
    /// Coulomb friction coefficient of the floor.
    pub friction: f64,
    /// Gravity along `down`, m/s2.
    pub gravity_m_per_s2: f64,
}

/// Standard gravity, m/s2 (exact by definition).
pub const STANDARD_GRAVITY_M_PER_S2: f64 = 9.80665;

impl StructuralImpactSettings {
    /// The reason a value is not usable, or `None`.
    pub fn invalid(&self) -> Option<&'static str> {
        let friction = |value: f64| value.is_finite() && value >= 0.0;
        if let Some(drop) = &self.drop {
            let length = drop.down.iter().map(|d| d * d).sum::<f64>();
            if !(drop.speed_m_per_s.is_finite() && drop.speed_m_per_s > 0.0) {
                return Some("a drop needs a positive impact speed");
            }
            if !length.is_finite() || (length - 1.0).abs() > 1e-9 {
                return Some("the direction of a drop must be a unit vector");
            }
            if !(drop.gravity_m_per_s2.is_finite() && drop.gravity_m_per_s2 >= 0.0) {
                return Some("gravity must not be negative");
            }
            if !friction(drop.friction) {
                return Some("the floor's friction coefficient must not be negative");
            }
        }
        if !self.part_contact_friction.is_none_or(friction) {
            return Some("the friction coefficient between parts must not be negative");
        }
        if !(0.0..=1.0).contains(&self.added_mass_limit) {
            return Some("the added mass limit must lie between 0 and 1");
        }
        None
    }
}

/// Physics settings of a fluid step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FluidSettings {
    pub turbulence: Option<crate::FluidTurbulence>,
}

/// A modal extraction's eigensolver and its inertia residual-vector directions (modal_solver.rs).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct StructuralModalBasisSettings {
    pub residual_vector_directions: Vec<crate::SpectrumDirection>,
    pub solver_method: super::super::modal_solver::ModalSolverMethod,
}

/// Static correction of a modal-reduced frequency sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalStaticCorrection {
    /// Solve in the retained modes (and any residual vectors of the basis) only.
    None,
    /// Also span the static response to the sweep's applied load, so the reduced space contains
    /// the exact quasi-static solution and the modal truncation error falls with frequency.
    AppliedLoads,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralModalFrequencySettings {
    pub static_correction: ModalStaticCorrection,
}

/// Kinematic description of a structural nonlinear step. Small strain keeps the reference
/// configuration for strain and equilibrium; large deformation is the total Lagrangian form
/// (Green-Lagrange strain, second Piola-Kirchhoff stress, consistent material plus geometric
/// tangent) for large displacement and large rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StructuralKinematics {
    SmallStrain,
    LargeDeformation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralNonlinearSettings {
    pub kinematics: StructuralKinematics,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralRandomResponseSettings {
    pub modal_damping_ratio: f64,
    pub minimum_cumulative_mass_ratio: f64,
}

impl ProcedureStep {
    /// Residual-vector directions an authored structural modal extraction requests.
    pub fn modal_residual_vector_directions(&self) -> &[crate::SpectrumDirection] {
        match &self.settings {
            ProcedureSettings::StructuralModalBasis(settings) => {
                &settings.residual_vector_directions
            }
            _ => &[],
        }
    }

    /// Static correction of a modal-reduced frequency step; every other step has none.
    pub fn modal_static_correction(&self) -> ModalStaticCorrection {
        match self.settings {
            ProcedureSettings::StructuralModalFrequency(settings) => settings.static_correction,
            _ => ModalStaticCorrection::None,
        }
    }

    /// Turbulence closure of a fluid step; `None` is laminar flow.
    pub fn fluid_turbulence(&self) -> Option<crate::FluidTurbulence> {
        match self.settings {
            ProcedureSettings::Fluid(settings) => settings.turbulence,
            _ => None,
        }
    }

    /// Settings of a structural impact step; `None` for every other step.
    pub fn structural_impact_settings(&self) -> Option<StructuralImpactSettings> {
        match self.settings {
            ProcedureSettings::StructuralImpact(settings) => Some(settings),
            _ => None,
        }
    }

    /// Kinematics of a structural nonlinear step; every other step is small strain.
    pub fn structural_kinematics(&self) -> StructuralKinematics {
        match self.settings {
            ProcedureSettings::StructuralNonlinear(settings) => settings.kinematics,
            _ => StructuralKinematics::SmallStrain,
        }
    }
}
