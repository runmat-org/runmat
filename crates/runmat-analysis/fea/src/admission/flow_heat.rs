//! What a study of coolant flow and heat takes over time. `runmat check` applies the rule to the
//! realized study before meshing; the run applies it again to the compiled model, where the
//! values of generated signals are known.

use runmat_analysis_core::{
    AnalysisConstraint, AnalysisModel, AnalysisProcedure, AuthoredBoundaryKind,
    AuthoredConstraintKind, BoundaryOperator, CoupledPhysicsFamily, FluidConstraintKind,
    PhysicalSignal, PhysicsFamily, PrescribedValue, ProcedureStep, RealizedStudy, Signal, SignalId,
    SignalKnotValue, SignalRepresentation, TabulatedSignalDomain, ThermalConstraintKind,
};

use super::{study::AdmissionIssue, thermal_stress::selects};

/// Code of the refusal of a load or constraint that changes over time.
pub const VARYING_INPUT_CODE: &str = "fea.admission.varying_input";

fn solves_over_time(step: &ProcedureStep) -> bool {
    step.family == PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer)
        && step.procedure == AnalysisProcedure::TransientResponse
}

fn signal_varies<Q: PartialEq>(signal: &Signal<Q>) -> bool {
    match &signal.representation {
        SignalRepresentation::Tabulated(table) => {
            table.domain == TabulatedSignalDomain::TimeSeconds
                && (table
                    .knots
                    .iter()
                    .any(|knot| matches!(knot.value, SignalKnotValue::Jump { .. }))
                    || table
                        .knots
                        .windows(2)
                        .any(|pair| pair[0].value != pair[1].value))
        }
        SignalRepresentation::Waveform(_) => true,
        // The values of a generated signal are known in the compiled model.
        SignalRepresentation::Constant(_)
        | SignalRepresentation::Generator(_)
        | SignalRepresentation::Artifact(_) => false,
    }
}

/// Whether a signal has more than one value over time. The other quantities belong to no load or
/// constraint of a study of flow and heat.
fn varies(signals: &[PhysicalSignal], id: &SignalId) -> bool {
    signals
        .iter()
        .filter(|signal| signal.signal_id() == id)
        .any(|signal| match signal {
            PhysicalSignal::Velocity(signal) => signal_varies(signal),
            PhysicalSignal::Pressure(signal) => signal_varies(signal),
            PhysicalSignal::BodyForceDensity(signal) => signal_varies(signal),
            PhysicalSignal::MassFlowRate(signal) => signal_varies(signal),
            PhysicalSignal::Temperature(signal) => signal_varies(signal),
            PhysicalSignal::HeatFlux(signal) => signal_varies(signal),
            PhysicalSignal::HeatGenerationDensity(signal) => signal_varies(signal),
            _ => false,
        })
}

fn value_varies<T>(signals: &[PhysicalSignal], value: &PrescribedValue<T>) -> bool {
    matches!(value, PrescribedValue::Signal(id) if varies(signals, id))
}

fn issue(word: &str, id: &str) -> AdmissionIssue {
    AdmissionIssue {
        code: VARYING_INPUT_CODE,
        pending: None,
        message: format!(
            "{word} `{id}` changes over time, which a study of coolant flow and heat can't use yet. Use a constant value."
        ),
    }
}

/// The loads and constraints of an authored study that change over time.
pub(super) fn authored_varying_inputs(realized: &RealizedStudy) -> Vec<AdmissionIssue> {
    let steps = realized
        .sequence
        .steps
        .iter()
        .filter(|step| solves_over_time(step))
        .collect::<Vec<_>>();
    if steps.is_empty() {
        return Vec::new();
    }
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    let applied = |id: &String| {
        models()
            .flat_map(|model| &model.excitation_cases)
            .filter(|case| steps.iter().any(|step| selects(step, case)))
            .any(|case| case.excitation_ids.contains(id))
    };
    let mut issues = Vec::new();
    for model in models() {
        let signals = &model.signals;
        for load in &model.excitations {
            if varies(signals, &load.signal_id) && applied(&load.excitation_id) {
                issues.push(issue("Load", &load.excitation_id));
            }
        }
        for load in &model.boundaries {
            let varying = match &load.kind {
                AuthoredBoundaryKind::ThermalHeatFlux { value } => value_varies(signals, value),
                AuthoredBoundaryKind::ThermalConvection {
                    ambient_temperature,
                    ..
                }
                | AuthoredBoundaryKind::ThermalRadiation {
                    ambient_temperature,
                    ..
                } => value_varies(signals, ambient_temperature),
                AuthoredBoundaryKind::FluidOutletPressure { value } => value_varies(signals, value),
                _ => false,
            };
            if varying {
                issues.push(issue("Load", &load.boundary_id));
            }
        }
        for constraint in &model.constraints {
            let varying = match &constraint.kind {
                AuthoredConstraintKind::ThermalTemperature { value, .. } => {
                    value_varies(signals, value)
                }
                AuthoredConstraintKind::FluidVelocity { value, .. }
                | AuthoredConstraintKind::FluidMovingWall {
                    velocity: value, ..
                } => value_varies(signals, value),
                AuthoredConstraintKind::FluidPressureReference { value, .. } => {
                    value_varies(signals, value)
                }
                _ => false,
            };
            if varying {
                issues.push(issue("Constraint", &constraint.constraint_id));
            }
        }
    }
    issues
}

/// The first load or constraint of a compiled study that changes over time.
pub(crate) fn varying_input(model: &AnalysisModel, step: &ProcedureStep) -> Option<AdmissionIssue> {
    if !solves_over_time(step) {
        return None;
    }
    let signals = &model.signals;
    // A selection that can't be read is refused where the loads are applied.
    let mut loads = crate::excitation::active_actions(model, Some(step))
        .ok()
        .into_iter()
        .flatten()
        .map(|active| active.action.excitation())
        .filter(|load| varies(signals, &load.signal_id))
        .map(|load| issue("Load", &load.excitation_id.0));
    let mut boundaries = model
        .boundaries
        .iter()
        .filter(|load| match &load.operator {
            BoundaryOperator::ThermalHeatFlux { value } => value_varies(signals, value),
            BoundaryOperator::ThermalConvection {
                ambient_temperature,
                ..
            }
            | BoundaryOperator::ThermalRadiation {
                ambient_temperature,
                ..
            } => value_varies(signals, ambient_temperature),
            BoundaryOperator::FluidOutletPressure { value } => value_varies(signals, value),
            _ => false,
        })
        .map(|load| issue("Load", &load.boundary_id));
    let mut constraints = model
        .constraints
        .iter()
        .filter(|constraint| match constraint {
            AnalysisConstraint::Thermal(constraint) => {
                matches!(&constraint.kind, ThermalConstraintKind::Prescribed { value, .. } if value_varies(signals, value))
            }
            AnalysisConstraint::Fluid(constraint) => match &constraint.kind {
                FluidConstraintKind::PrescribedVelocity { value, .. }
                | FluidConstraintKind::MovingWall {
                    velocity: value, ..
                } => value_varies(signals, value),
                FluidConstraintKind::PressureReference { value, .. } => {
                    value_varies(signals, value)
                }
                _ => false,
            },
            _ => false,
        })
        .map(|constraint| issue("Constraint", constraint.constraint_id()));
    loads
        .next()
        .or_else(|| boundaries.next())
        .or_else(|| constraints.next())
}
