use super::*;
use crate::execution::electrothermal::{electrical_part, thermal_part};
use crate::{ComputeBackend, ThermalProcedureControl};
use runmat_analysis_core::*;

/// Ten 1 s steps of the coupled test bar, whose supply current follows `supply`.
fn bar(
    supply: SignalRepresentation<ElectricCurrent>,
    edit: impl FnOnce(&mut AnalysisModel),
) -> (AnalysisModel, ThermalWorkload) {
    let mut model = crate::execution::electrothermal::tests::coupled::coupled_model();
    let sample_count = match &supply {
        SignalRepresentation::Tabulated(table) => table.knots.len(),
        SignalRepresentation::Constant(_) => 1,
        _ => 0,
    };
    for signal in &mut model.signals {
        if let PhysicalSignal::ElectricCurrent(signal) = signal {
            signal.representation = supply.clone();
            signal.evidence.sample_count = sample_count;
        }
    }
    let mut step = ProcedureStep::thermal_transient("heat");
    step.family = PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal);
    step.independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: 10.0,
        interval_count: 10,
    };
    model.sequence = AnalysisSequence::from_steps("joule", vec![step]);
    edit(&mut model);
    let step = model.sequence.steps[0].clone();
    let thermal = ThermalWorkload {
        model: thermal_part(&model, &step),
        step_id: ProcedureStepId("heat".into()),
        backend: ComputeBackend::Cpu,
        procedure: ThermalProcedureControl::BackwardEuler { snapshot_count: 11 },
        residual_target: 1e-9,
        initial_fields: vec![],
    };
    (electrical_part(&model, &step), thermal)
}

fn scalar<Q>(value: Q) -> SignalOrdinate<Q> {
    SignalOrdinate::Real(SignalValue::Scalar(value))
}

/// `on` until `time_s`, then `off`.
fn switched<Q: Copy>(time_s: f64, on: Q, off: Q) -> SignalRepresentation<Q> {
    SignalRepresentation::Tabulated(TabulatedSignal {
        domain: TabulatedSignalDomain::TimeSeconds,
        knots: vec![
            SignalKnot::continuous(0.0, scalar(on)),
            SignalKnot::jump(
                time_s,
                scalar(on),
                scalar(off),
                SignalPointContinuity::Right,
            ),
            SignalKnot::continuous(20.0, scalar(off)),
        ],
        interpolation: SignalInterpolation::Linear,
        extrapolation: SignalExtrapolation::Reject,
    })
}

fn switched_off(time_s: f64) -> SignalRepresentation<ElectricCurrent> {
    switched(
        time_s,
        ElectricCurrent::new(30.0),
        ElectricCurrent::new(0.0),
    )
}

fn waveform(
    kind: StandardWaveformKind,
    start: f64,
    duration: f64,
) -> SignalRepresentation<ElectricCurrent> {
    SignalRepresentation::Waveform(StandardWaveform {
        kind,
        amplitude: SignalValue::Scalar(ElectricCurrent::new(30.0)),
        offset: None,
        start_seconds: runmat_types::physical::Time::new(start),
        duration_seconds: Some(runmat_types::physical::Time::new(duration)),
        frequency_hz: (kind == StandardWaveformKind::Sine)
            .then(|| runmat_types::physical::Frequency::new(1.0 / duration)),
        phase_radians: runmat_types::physical::Angle::new(0.0),
        duty_cycle: (kind == StandardWaveformKind::RectangularPulse).then_some(1.0),
    })
}

fn derive(model: &(AnalysisModel, ThermalWorkload)) -> CoupledSchedule {
    CoupledSchedule::derive(&model.0, &model.1).unwrap()
}

fn seconds() -> Vec<f64> {
    (0..=10).map(f64::from).collect()
}

#[test]
fn a_jump_between_steps_adds_its_time_and_keeps_every_step() {
    let schedule = derive(&bar(switched_off(4.5), |_| {}));
    let mut expected = seconds();
    expected.insert(5, 4.5);
    assert_eq!(schedule.points_s, expected);
    assert_eq!(schedule.jumps_s[5], Some((4.5, 4.5)));
    assert_eq!(schedule.jumps_s.iter().flatten().count(), 1);
}

#[test]
fn a_jump_at_a_step_or_at_the_end_adds_no_time() {
    for (time_s, index) in [(5.0, 5), (10.0, 10)] {
        let schedule = derive(&bar(switched_off(time_s), |_| {}));
        assert_eq!(schedule.points_s, seconds());
        assert_eq!(schedule.jumps_s[index], Some((time_s, time_s)));
        assert_eq!(schedule.jumps_s.iter().flatten().count(), 1);
    }
}

#[test]
fn a_supply_without_a_jump_keeps_the_thermal_schedule() {
    for supply in [
        SignalRepresentation::Constant(SignalValue::Scalar(ElectricCurrent::new(30.0))),
        // The kinks of a waveform and a sine that ends on a zero crossing are not jumps.
        waveform(StandardWaveformKind::TriangularPulse, 0.5, 4.0),
        waveform(StandardWaveformKind::HalfSinePulse, 0.5, 4.0),
        waveform(StandardWaveformKind::Sine, 0.5, 4.0),
        waveform(StandardWaveformKind::Ramp, 0.5, 4.0),
    ] {
        let schedule = derive(&bar(supply, |_| {}));
        assert_eq!(schedule.points_s, seconds());
        assert!(schedule.jumps_s.iter().all(Option::is_none));
    }
}

#[test]
fn a_rectangular_pulse_jumps_at_both_ends() {
    let pulse = waveform(StandardWaveformKind::RectangularPulse, 1.5, 2.5);
    let schedule = derive(&bar(pulse, |_| {}));
    let mut expected = seconds();
    expected.insert(2, 1.5);
    assert_eq!(schedule.points_s, expected);
    assert_eq!(schedule.jumps_s[2], Some((1.5, 1.5)));
    assert_eq!(schedule.jumps_s[5], Some((4.0, 4.0)));
    assert_eq!(schedule.jumps_s.iter().flatten().count(), 2);
}

#[test]
fn a_jumping_voltage_is_a_time_of_the_solve() {
    let constant = SignalRepresentation::Constant(SignalValue::Scalar(ElectricCurrent::new(30.0)));
    let schedule = derive(&bar(constant, |model| {
        for constraint in &mut model.constraints {
            if let AnalysisConstraint::Electrical(constraint) = constraint {
                if let ElectricalConstraintKind::PrescribedPotential { value, .. } =
                    &mut constraint.kind
                {
                    *value = PrescribedValue::Signal(SignalId("ground".into()));
                }
            }
        }
        model
            .signals
            .push(PhysicalSignal::ElectricPotential(Signal {
                signal_id: SignalId("ground".into()),
                shape: SignalShape::Scalar,
                frame: None,
                representation: switched(
                    2.25,
                    ElectricPotential::new(1.0),
                    ElectricPotential::new(0.0),
                ),
                precision: SignalPrecision::Real64,
                provenance: SignalProvenance::Authored,
                evidence: SignalApproximationEvidence {
                    max_absolute_error: Some(0.0),
                    max_relative_error: Some(0.0),
                    derivative_max_absolute_error: None,
                    sample_count: 3,
                },
            }));
    }));
    assert_eq!(schedule.points_s[3], 2.25);
    assert_eq!(schedule.jumps_s[3], Some((2.25, 2.25)));
}

#[test]
fn a_jump_that_misses_a_step_only_by_rounding_is_sampled_at_its_own_time() {
    // 0.1 s + 0.7 s is 0.7999999999999999 s, and eight steps of 0.1 s end at 0.8 s.
    let end = 0.1 + 0.7;
    assert_ne!(end, 0.8);
    let pulse = waveform(StandardWaveformKind::RectangularPulse, 0.1, 0.7);
    let schedule = derive(&bar(pulse, |model| {
        model.sequence.steps[0].independent_domain = IndependentDomain::TimeSeconds {
            origin: 0.0,
            start: 0.0,
            end: 1.0,
            interval_count: 10,
        };
    }));
    assert_eq!(schedule.points_s.len(), 11);
    assert_eq!(schedule.jumps_s[8], Some((end, end)));
    assert!((schedule.points_s[8] - 0.8).abs() < 1e-12);
}

#[test]
fn a_jump_beyond_the_admitted_time_points_says_what_to_change() {
    let at_limit = |time_s| {
        bar(switched_off(time_s), |model| {
            model.sequence.steps[0].accuracy.resources.maximum_samples = 11;
        })
    };
    assert_eq!(derive(&at_limit(5.0)).points_s.len(), 11);
    let model = at_limit(4.5);
    let error = CoupledSchedule::derive(&model.0, &model.1)
        .err()
        .expect("twelve time points exceed eleven")
        .to_string();
    assert!(
        error.contains("a voltage or current jumps need more than the 11 time points")
            && error.contains("use a larger time_step"),
        "{error}"
    );
}
