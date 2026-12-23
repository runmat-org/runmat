//! Wire shapes of the retained coupled and transient fluid originals, filled with
//! maximum-width placeholder values for profiling.

use super::Repeated;
use serde::Serialize;

/// Same variant names as the retained `FluidRetainedOriginal` wire enum.
#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum RetainedShape<S, T, F = (), E = (), G = ()> {
    Steady(S),
    Transient(T),
    FluidStructure(G),
    FluidStructureTransient(G),
    ConjugateHeatTransient(G),
    ConjugateHeat { flow: F, energy: E },
}

/// Field order of `ConjugateHeatTransientResult`, with maximum-width placeholder values.
#[derive(Serialize)]
pub(super) struct ConjugateHeatTransientShape<F> {
    pub(super) flow: F,
    pub(super) departure_time_s: f64,
    pub(super) departure: crate::physics::conjugate_heat::ConjugateHeatResult,
    pub(super) energy: crate::physics::conjugate_heat::ConjugateHeatResult,
    pub(super) steps: Repeated<crate::physics::conjugate_heat::ConjugateHeatStep>,
}

/// Field order of `FluidStructureTransientResult`, with maximum-width placeholder values.
#[derive(Serialize)]
pub(super) struct FluidStructureTransientShape<F> {
    pub(super) start_time_s: f64,
    pub(super) departure_time_s: f64,
    pub(super) departure_displacement_m: Repeated<[f64; 3]>,
    pub(super) departure_structure: crate::physics::fluid_structure::NewmarkState,
    pub(super) departure_flow: crate::physics::fluid_structure::FluidStructureFlowState,
    pub(super) departure_load: Repeated<f64>,
    pub(super) displacement_m: Repeated<[f64; 3]>,
    pub(super) structure: crate::physics::fluid_structure::NewmarkState,
    pub(super) flow: F,
    pub(super) steps: Repeated<crate::physics::fluid_structure::FluidStructureStepEvidence>,
    pub(super) energy_relative_residual: f64,
}

/// Field order of `FluidStructureResult`, with maximum-width placeholder values.
#[derive(Serialize)]
pub(super) struct FluidStructureShape<F> {
    pub(super) displacement_m: Repeated<[f64; 3]>,
    pub(super) structural_response_m: Repeated<[f64; 3]>,
    pub(super) flow: F,
    pub(super) coupling_iterations: usize,
    pub(super) evidence: crate::physics::fluid_structure::FluidStructureEvidence,
}
