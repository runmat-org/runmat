//! Counted original active signal events; no private hash inventory or growing event buffer.
use super::*;
use runmat_analysis_core::{SignalValue, TabulatedSignal};

pub(crate) fn time_breakpoints(
    model: &AnalysisModel,
    step: &ProcedureStep,
    start_time_s: f64,
    end_time_s: f64,
) -> Result<Vec<f64>, RealizationError> {
    time_breakpoints_profiled(
        model,
        step,
        start_time_s,
        end_time_s,
        step.accuracy.resources.resident_byte_budget(),
    )
    .map(|(points, _)| points)
}

/// [`time_breakpoints`] without the changes of tables that are constant between their times.
/// The flow procedures sample those tables at the ends of their steps.
pub(crate) fn written_time_breakpoints(
    model: &AnalysisModel,
    step: &ProcedureStep,
    start_time_s: f64,
    end_time_s: f64,
) -> Result<Vec<f64>, RealizationError> {
    collect_events(
        model,
        step,
        start_time_s,
        end_time_s,
        step.accuracy.resources.resident_byte_budget(),
        TimeEvents::WrittenBreakpoints,
    )
    .map(|(points, _)| points)
}

/// The sample a transient that starts at `start_time_s` begins with. Nothing before the start
/// acts, so a signal that changes there begins with its value after the change.
pub(crate) fn transient_start(
    model: &AnalysisModel,
    step: &ProcedureStep,
    start_time_s: f64,
) -> Result<ExcitationSamplePoint<'static>, RealizationError> {
    let (changes, _) = collect_events(
        model,
        step,
        start_time_s.next_down(),
        start_time_s,
        step.accuracy.resources.resident_byte_budget(),
        TimeEvents::ChangesAfter,
    )?;
    Ok(ExcitationSamplePoint::TimeSeconds {
        value: start_time_s,
        approach: if changes.is_empty() {
            SignalSampleApproach::At
        } else {
            SignalSampleApproach::RightLimit
        },
    })
}

/// The times at which an active signal has two different one-sided values. Unlike
/// [`time_breakpoints`], this leaves out a waveform's kinks, such as the ends of a ramp.
pub(crate) fn time_jumps(
    model: &AnalysisModel,
    step: &ProcedureStep,
    start_time_s: f64,
    end_time_s: f64,
) -> Result<Vec<f64>, RealizationError> {
    collect_events(
        model,
        step,
        start_time_s,
        end_time_s,
        step.accuracy.resources.resident_byte_budget(),
        TimeEvents::Jumps,
    )
    .map(|(points, _)| points)
}

/// Return the same original points and their admitted construction workspace.
pub(crate) fn time_breakpoints_profiled(
    model: &AnalysisModel,
    step: &ProcedureStep,
    start_time_s: f64,
    end_time_s: f64,
    maximum_resident_bytes: u64,
) -> Result<(Vec<f64>, u64), RealizationError> {
    collect_events(
        model,
        step,
        start_time_s,
        end_time_s,
        maximum_resident_bytes,
        TimeEvents::Breakpoints,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TimeEvents {
    /// Jumps and the kinks of waveforms.
    Breakpoints,
    /// Breakpoints without the changes a table has by its interpolation or extrapolation.
    WrittenBreakpoints,
    Jumps,
    /// The times of a table whose value just after differs from the value at the time.
    ChangesAfter,
}

fn collect_events(
    model: &AnalysisModel,
    step: &ProcedureStep,
    start_time_s: f64,
    end_time_s: f64,
    maximum_resident_bytes: u64,
    kind: TimeEvents,
) -> Result<(Vec<f64>, u64), RealizationError> {
    use crate::topology::storage::{add, reserve, slots, SortedKeys};
    // Activation checks temporarily own one original object identifier at a time.
    let identifier_bytes = model
        .boundaries
        .iter()
        .map(|v| v.boundary_id.len())
        .chain(model.constraints.iter().map(|v| v.constraint_id().len()))
        .chain(
            model
                .excitations
                .iter()
                .map(|v| v.excitation().excitation_id.0.len()),
        )
        .max()
        .unwrap_or(0) as u64;
    if identifier_bytes > maximum_resident_bytes {
        return Err(RealizationError::resident_ceiling(
            "time event identifier workspace exceeds resident ceiling",
            identifier_bytes,
            maximum_resident_bytes,
        ));
    }
    let actions = super::super::activation::active_actions(model, Some(step))?;
    let mut count = Some(actions.clone().count());
    collect_constraint_signal_ids(model, step, &mut |_| {
        count = count.and_then(|v| v.checked_add(1));
    });
    let count = count.ok_or_else(|| RealizationError::new("active signal count overflow"))?;
    let key_bytes = slots::<&str>(count).map_err(storage_error)?;
    let id_workspace = add(key_bytes, identifier_bytes).map_err(storage_error)?;
    if id_workspace > maximum_resident_bytes {
        return Err(RealizationError::resident_ceiling(
            "time event key workspace exceeds resident ceiling",
            id_workspace,
            maximum_resident_bytes,
        ));
    }
    let mut ids = reserve(count).map_err(storage_error)?;
    ids.extend(actions.map(|a| a.action.excitation().signal_id.0.as_str()));
    collect_constraint_signal_ids(model, step, &mut |id| ids.push(id));
    let active_signal_ids = SortedKeys::from_entries(ids).map_err(storage_error)?;
    let mut count = Some(0usize);
    visit_events(
        model,
        &active_signal_ids,
        start_time_s,
        end_time_s,
        kind,
        &mut |_| {
            count = count.and_then(|v| v.checked_add(1));
        },
    );
    let count = count.ok_or_else(|| RealizationError::new("time event count overflow"))?;
    let event_workspace =
        add(key_bytes, slots::<f64>(count).map_err(storage_error)?).map_err(storage_error)?;
    if event_workspace > maximum_resident_bytes {
        return Err(RealizationError::resident_ceiling(
            "time event workspace exceeds resident ceiling",
            event_workspace,
            maximum_resident_bytes,
        ));
    }
    let mut events = reserve(count).map_err(storage_error)?;
    visit_events(
        model,
        &active_signal_ids,
        start_time_s,
        end_time_s,
        kind,
        &mut |value| events.push(value),
    );
    events.sort_unstable_by(f64::total_cmp);
    events.dedup_by(|left, right| left.to_bits() == right.to_bits());
    Ok((events, id_workspace.max(event_workspace)))
}

fn visit_events(
    model: &AnalysisModel,
    active_signal_ids: &crate::topology::storage::SortedKeys<&str>,
    start_time_s: f64,
    end_time_s: f64,
    kind: TimeEvents,
    visitor: &mut impl FnMut(f64),
) {
    macro_rules! collect {
        ($signal:expr) => {
            visit_signal_events(
                $signal,
                start_time_s,
                end_time_s,
                kind,
                |value| value.canonical_value(),
                visitor,
            )
        };
    }
    for signal in &model.signals {
        if !active_signal_ids.contains(&signal.signal_id().0.as_str()) {
            continue;
        }
        match signal {
            PhysicalSignal::Displacement(signal) => collect!(signal),
            PhysicalSignal::Rotation(signal) => collect!(signal),
            PhysicalSignal::Velocity(signal) => collect!(signal),
            PhysicalSignal::Acceleration(signal) => collect!(signal),
            PhysicalSignal::AngularVelocity(signal) => collect!(signal),
            PhysicalSignal::AngularAcceleration(signal) => collect!(signal),
            PhysicalSignal::Force(signal) => collect!(signal),
            PhysicalSignal::Moment(signal) => collect!(signal),
            PhysicalSignal::Traction(signal) => collect!(signal),
            PhysicalSignal::Pressure(signal) => collect!(signal),
            PhysicalSignal::BodyForceDensity(signal) => collect!(signal),
            PhysicalSignal::Temperature(signal) => collect!(signal),
            PhysicalSignal::TemperatureDifference(signal) => collect!(signal),
            PhysicalSignal::HeatFlux(signal) => collect!(signal),
            PhysicalSignal::HeatGenerationDensity(signal) => collect!(signal),
            PhysicalSignal::HeatRate(signal) => collect!(signal),
            PhysicalSignal::ElectricPotential(signal) => collect!(signal),
            PhysicalSignal::ElectricCurrent(signal) => collect!(signal),
            PhysicalSignal::ElectricCharge(signal) => collect!(signal),
            PhysicalSignal::ElectricCurrentDensity(signal) => collect!(signal),
            PhysicalSignal::ElectricChargeDensity(signal) => collect!(signal),
            PhysicalSignal::MagneticVectorPotential(signal) => collect!(signal),
            PhysicalSignal::MassFlowRate(signal) => collect!(signal),
            PhysicalSignal::VolumeFlowRate(signal) => collect!(signal),
        }
    }
}
fn storage_error(error: crate::topology::storage::TopologyStorageError) -> RealizationError {
    RealizationError::new(error.to_string())
}

fn collect_constraint_signal_ids<'a>(
    model: &'a AnalysisModel,
    step: &ProcedureStep,
    ids: &mut impl FnMut(&'a str),
) {
    use runmat_analysis_core::{
        AnalysisConstraint, BoundaryOperator, CoupledPhysicsFamily, ElectricalConstraintKind,
        FluidConstraintKind, PhysicsFamily, StructuralConstraintKind, ThermalConstraintKind,
    };
    let structural = matches!(
        step.family,
        PhysicsFamily::Structural | PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical)
    );
    let thermal = matches!(
        step.family,
        PhysicsFamily::Thermal
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical)
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer)
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal)
    );
    let fluid = matches!(
        step.family,
        PhysicsFamily::Fluid
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer)
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::FluidStructureInteraction)
    );
    let electrical = matches!(
        step.family,
        PhysicsFamily::Electromagnetic
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal)
    );
    for boundary in &model.boundaries {
        if fluid
            && step.object_is_active(&runmat_analysis_core::StepObjectRef::Boundary(
                boundary.boundary_id.clone(),
            ))
        {
            if let BoundaryOperator::FluidOutletPressure { value } = &boundary.operator {
                insert_prescribed_id(ids, value);
            }
        }
    }
    for constraint in &model.constraints {
        if !step.object_is_active(&runmat_analysis_core::StepObjectRef::Constraint(
            constraint.constraint_id().to_string(),
        )) {
            continue;
        }
        match constraint {
            AnalysisConstraint::Structural(constraint) if structural => match &constraint.kind {
                StructuralConstraintKind::Prescribed(value) => {
                    for translation in &value.translations {
                        insert_prescribed_id(ids, &translation.value);
                    }
                    for rotation in &value.rotations {
                        insert_prescribed_id(ids, &rotation.value);
                    }
                }
                StructuralConstraintKind::NormalDisplacement { value, .. } => {
                    insert_prescribed_id(ids, value)
                }
                StructuralConstraintKind::PrescribedMotion(motion) => {
                    for translation in &motion.translations {
                        let runmat_analysis_core::StructuralKinematicHistory::AccelerationDriven {
                            acceleration,
                            ..
                        } = &translation.history;
                        ids(acceleration.0 .0.as_str());
                    }
                }
                _ => {}
            },
            AnalysisConstraint::Fluid(constraint) if fluid => match &constraint.kind {
                FluidConstraintKind::PrescribedVelocity { value, .. } => {
                    insert_prescribed_id(ids, value)
                }
                FluidConstraintKind::MovingWall { velocity, .. } => {
                    insert_prescribed_id(ids, velocity)
                }
                FluidConstraintKind::PressureReference { value, .. } => {
                    insert_prescribed_id(ids, value)
                }
                _ => {}
            },
            AnalysisConstraint::Thermal(constraint) if thermal => match &constraint.kind {
                ThermalConstraintKind::Prescribed { value, .. } => insert_prescribed_id(ids, value),
                ThermalConstraintKind::AffineJump {
                    temperature_jump, ..
                } => insert_prescribed_id(ids, temperature_jump),
                _ => {}
            },
            AnalysisConstraint::Electrical(constraint) if electrical => match &constraint.kind {
                ElectricalConstraintKind::PrescribedPotential { value, .. } => {
                    insert_prescribed_id(ids, value)
                }
                ElectricalConstraintKind::IntegralCurrent { value, .. } => {
                    insert_prescribed_id(ids, value)
                }
                _ => {}
            },
            _ => {}
        }
    }
}

fn insert_prescribed_id<'a, Q>(
    ids: &mut impl FnMut(&'a str),
    value: &'a runmat_analysis_core::PrescribedValue<Q>,
) {
    if let runmat_analysis_core::PrescribedValue::Signal(signal_id) = value {
        ids(signal_id.0.as_str());
    }
}

fn visit_signal_events<Q: PartialEq>(
    signal: &Signal<Q>,
    start: f64,
    end: f64,
    kind: TimeEvents,
    component: impl Fn(&Q) -> f64,
    visitor: &mut impl FnMut(f64),
) {
    match &signal.representation {
        SignalRepresentation::Tabulated(table)
            if table.domain == TabulatedSignalDomain::TimeSeconds =>
        {
            for (index, knot) in table.knots.iter().enumerate() {
                if knot.abscissa <= start || knot.abscissa > end {
                    continue;
                }
                let written = matches!(knot.value, SignalKnotValue::Jump { .. });
                if match kind {
                    TimeEvents::WrittenBreakpoints => written,
                    TimeEvents::Breakpoints | TimeEvents::Jumps => {
                        written || table_changes_at(table, index, &component)
                    }
                    TimeEvents::ChangesAfter => {
                        right_limit(&table.knots, index, table.interpolation)
                            != point_ordinate(knot)
                            || (index + 1 == table.knots.len()
                                && ends_beside_a_value(table, index, &component))
                    }
                } {
                    visitor(knot.abscissa);
                }
            }
        }
        SignalRepresentation::Waveform(waveform) => {
            for value in super::super::waveform::breakpoints(waveform, start, end) {
                if match kind {
                    TimeEvents::Breakpoints | TimeEvents::WrittenBreakpoints => true,
                    TimeEvents::Jumps => super::super::waveform::jumps_at(waveform, value),
                    TimeEvents::ChangesAfter => false,
                } {
                    visitor(value);
                }
            }
        }
        _ => {}
    }
}

/// Whether a table without a written jump at knot `index` has two values there: a constant value
/// ends and another begins, or `extrapolation = zero` begins or ends beside a value that isn't
/// zero.
fn table_changes_at<Q: PartialEq>(
    table: &TabulatedSignal<Q>,
    index: usize,
    component: &impl Fn(&Q) -> f64,
) -> bool {
    let (knots, interpolation) = (&table.knots, table.interpolation);
    let edge = index == 0 || index + 1 == knots.len();
    left_limit(knots, index, interpolation) != right_limit(knots, index, interpolation)
        || (edge && ends_beside_a_value(table, index, component))
}

fn ends_beside_a_value<Q>(
    table: &TabulatedSignal<Q>,
    index: usize,
    component: &impl Fn(&Q) -> f64,
) -> bool {
    table.extrapolation == SignalExtrapolation::Zero
        && !is_zero(point_ordinate(&table.knots[index]), component)
}

fn is_zero<Q>(ordinate: &SignalOrdinate<Q>, component: &impl Fn(&Q) -> f64) -> bool {
    let zero = |value: &SignalValue<Q>| match value {
        SignalValue::Scalar(value) => component(value) == 0.0,
        SignalValue::Vector3(values) => values.iter().all(|value| component(value) == 0.0),
        SignalValue::Tensor { values, .. } => values.iter().all(|value| component(value) == 0.0),
    };
    match ordinate {
        SignalOrdinate::Real(value) => zero(value),
        SignalOrdinate::Complex { real, imaginary } => zero(real) && zero(imaginary),
    }
}
