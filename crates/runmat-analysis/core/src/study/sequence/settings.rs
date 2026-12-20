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

    /// Kinematics of a structural nonlinear step; every other step is small strain.
    pub fn structural_kinematics(&self) -> StructuralKinematics {
        match self.settings {
            ProcedureSettings::StructuralNonlinear(settings) => settings.kinematics,
            _ => StructuralKinematics::SmallStrain,
        }
    }
}
