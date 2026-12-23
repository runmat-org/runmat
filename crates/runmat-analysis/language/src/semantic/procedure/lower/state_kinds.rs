//! State kinds a lowered procedure step retains for each physics family.

use runmat_analysis_core::{
    PhysicsFamily, StateCompleteness, StateId, StateKind, StateOutput, StatePersistence,
};

pub(super) fn state_output(id: &str, kind: StateKind) -> StateOutput {
    StateOutput {
        state_id: StateId(id.to_string()),
        kind,
        completeness: StateCompleteness::Complete,
        persistence: StatePersistence::UntilDependentsComplete,
    }
}

pub(super) fn static_state(family: PhysicsFamily) -> StateKind {
    match family {
        PhysicsFamily::Structural => StateKind::StructuralPrimary,
        PhysicsFamily::Thermal => StateKind::Thermal,
        PhysicsFamily::Electromagnetic => StateKind::ElectromagneticStatic,
        PhysicsFamily::Acoustic => StateKind::AcousticComplex,
        PhysicsFamily::Fluid => StateKind::Fluid,
        // A thermomechanical step solves the structure under its temperature field, and an
        // electrothermal step the temperature under Joule heating; their primary states are
        // those solutions. Other couplings exchange interface state.
        PhysicsFamily::Coupled(runmat_analysis_core::CoupledPhysicsFamily::Thermomechanical) => {
            StateKind::StructuralPrimary
        }
        PhysicsFamily::Coupled(runmat_analysis_core::CoupledPhysicsFamily::Electrothermal) => {
            StateKind::Thermal
        }
        PhysicsFamily::Coupled(_) => StateKind::CoupledInterface,
    }
}

pub(super) fn transient_state(family: PhysicsFamily) -> StateKind {
    match family {
        PhysicsFamily::Acoustic => StateKind::AcousticPressure,
        _ => static_state(family),
    }
}

pub(super) fn harmonic_state(family: PhysicsFamily) -> StateKind {
    match family {
        PhysicsFamily::Structural => StateKind::StructuralComplex,
        PhysicsFamily::Electromagnetic => StateKind::ElectromagneticComplex,
        PhysicsFamily::Acoustic => StateKind::AcousticComplex,
        _ => static_state(family),
    }
}
