//! Which step of a study starts from a declared initial condition.
use super::{AnalysisSequence, ProcedureStep, StateKind, StepObjectRef};
use crate::{
    physics_family_can_consume_state, AnalysisProcedure, AuthoredInitialCondition,
    AuthoredInitialConditionKind, CoupledPhysicsFamily, PhysicsFamily,
};

/// What a step does with its initial conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialStateUse {
    /// The step starts from its selected conditions.
    Selected,
    /// The step has the same solution with or without them, or its admission refuses every
    /// declared initial condition.
    Unused,
    /// The solution depends on the start, and the solver cannot take one.
    Unsupported,
}

impl ProcedureStep {
    pub fn initial_state_use(&self) -> InitialStateUse {
        match (self.family, self.procedure) {
            (
                PhysicsFamily::Structural
                | PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
                AnalysisProcedure::Nonlinear,
            ) => InitialStateUse::Unsupported,
            // Both refuse declared initial conditions at admission, with the reason.
            (PhysicsFamily::Acoustic, _)
            | (PhysicsFamily::Coupled(CoupledPhysicsFamily::FluidStructureInteraction), _) => {
                InitialStateUse::Unused
            }
            // A steady heat step iterates from its initial temperature.
            (
                PhysicsFamily::Thermal
                | PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal),
                _,
            )
            | (_, AnalysisProcedure::TransientResponse | AnalysisProcedure::Impact) => {
                InitialStateUse::Selected
            }
            _ => InitialStateUse::Unused,
        }
    }

    /// Whether this step's solution starts from a state of `kind`.
    pub fn starts_from(&self, kind: StateKind) -> bool {
        self.initial_state_use() == InitialStateUse::Selected
            && physics_family_can_consume_state(self.family, kind)
    }
}

impl AuthoredInitialConditionKind {
    /// The state a step starts from with this condition.
    pub fn state_kind(&self) -> StateKind {
        match self {
            Self::Displacement(_) => StateKind::StructuralPrimary,
            Self::Velocity(_) | Self::AngularVelocity(_) => StateKind::StructuralKinematics,
            Self::Temperature(_) => StateKind::Thermal,
            Self::ElectricPotential(_) | Self::MagneticVectorPotential(_) => {
                StateKind::ElectromagneticStatic
            }
            Self::AcousticPressure(_) => StateKind::AcousticComplex,
            Self::FluidPressure(_) | Self::FluidVelocity(_) => StateKind::Fluid,
        }
    }
}

/// A study of several steps in which a declared initial condition does not start exactly one.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InitialConditionOwnerError {
    #[error("Initial condition `{condition}` isn't used: no step of this study starts from it. Remove it from the model.")]
    NoStep { condition: String },
    #[error("Initial condition `{condition}` would start the steps {steps}, but it can start only one step of a study. Declare one initial condition for each of them, and name it in the step with `initial_conditions = [model.initial.<name>]`.")]
    SeveralSteps { condition: String, steps: String },
}

impl AnalysisSequence {
    /// The step that starts from `condition`, or `None` when the steps select other conditions.
    ///
    /// A step that lists no conditions takes every declared one. In a study of several steps
    /// that includes steps without a start of their own, such as the stress step after a
    /// warm-up, so only steps that start from this kind of state count there.
    pub fn step_started_by(
        &self,
        condition: &AuthoredInitialCondition,
    ) -> Result<Option<&ProcedureStep>, InitialConditionOwnerError> {
        let id = &condition.initial_condition_id;
        let object = StepObjectRef::InitialCondition(id.clone());
        let active = self
            .steps
            .iter()
            .filter(|step| step.object_is_active(&object))
            .collect::<Vec<_>>();
        let kind = condition.kind.state_kind();
        let started = active
            .iter()
            .copied()
            .filter(|step| step.starts_from(kind))
            .collect::<Vec<_>>();
        match started.as_slice() {
            [step] => Ok(Some(step)),
            // Every step that could start from it names other conditions.
            [] if self.steps.iter().any(|step| step.starts_from(kind)) => Ok(None),
            [] if active.len() < 2 => Ok(active.first().copied()),
            [] => Err(InitialConditionOwnerError::NoStep {
                condition: id.clone(),
            }),
            several => Err(InitialConditionOwnerError::SeveralSteps {
                condition: id.clone(),
                steps: several
                    .iter()
                    .map(|step| format!("`{}`", step.step_id.as_str()))
                    .collect::<Vec<_>>()
                    .join(", "),
            }),
        }
    }
}
