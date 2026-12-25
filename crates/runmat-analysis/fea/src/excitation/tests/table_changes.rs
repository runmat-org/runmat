//! Tables that are constant between their times, and tables that end beside a value that isn't
//! zero: where they change, and which value they have on each side.
use super::*;
use crate::excitation::{time_breakpoints, time_jumps, transient_start, written_time_breakpoints};
use runmat_analysis_core::{
    AnalysisModel, PhysicalSignal, SignalExtrapolation, SignalInterpolation, SignalKnot,
    SignalPointContinuity, SignalRepresentation, SignalSampleApproach,
};
use SignalExtrapolation::{HoldEndpoint, Reject, Zero};
use SignalInterpolation::{LeftEndpoint, Linear, RightEndpoint};

fn table(
    knots: &[(f64, f64)],
    interpolation: SignalInterpolation,
    extrapolation: SignalExtrapolation,
) -> AnalysisModel {
    let mut model = jump_force_model(SignalPointContinuity::Right);
    let PhysicalSignal::Force(signal) = &mut model.signals[0] else {
        unreachable!()
    };
    let SignalRepresentation::Tabulated(table) = &mut signal.representation else {
        unreachable!()
    };
    table.knots = knots
        .iter()
        .map(|(time, value)| SignalKnot::continuous(*time, force_ordinate(*value)))
        .collect();
    signal.evidence.sample_count = knots.len();
    set_table_policy(&mut model, interpolation, extrapolation);
    model
}

fn changes(model: &AnalysisModel, start: f64, end: f64) -> Vec<f64> {
    let step = &model.sequence.steps[0];
    let found = time_breakpoints(model, step, start, end).unwrap();
    assert_eq!(time_jumps(model, step, start, end).unwrap(), found);
    assert!(written_time_breakpoints(model, step, start, end)
        .unwrap()
        .is_empty());
    found
}

fn sides(model: &AnalysisModel, time: f64) -> [f64; 3] {
    [
        SignalSampleApproach::LeftLimit,
        SignalSampleApproach::At,
        SignalSampleApproach::RightLimit,
    ]
    .map(|approach| {
        force_x(
            model,
            ExcitationSamplePoint::TimeSeconds {
                value: time,
                approach,
            },
        )
    })
}

/// The value stays 5 between 2 s and 3 s.
const STAIRS: [(f64, f64); 5] = [(0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (3.0, 5.0), (4.0, 7.0)];

#[test]
fn a_left_endpoint_table_changes_where_the_next_value_begins() {
    let model = table(&STAIRS, LeftEndpoint, Reject);
    assert_eq!(changes(&model, 0.0, 10.0), [1.0, 2.0, 4.0]);
    assert_eq!(sides(&model, 1.0), [1.0, 2.0, 2.0]);
    assert_eq!(sides(&model, 2.0), [2.0, 5.0, 5.0]);
    assert_eq!(sides(&model, 3.0), [5.0, 5.0, 5.0]);
    assert_eq!(sides(&model, 1.5), [2.0, 2.0, 2.0]);
}

#[test]
fn a_right_endpoint_table_changes_just_after_its_times() {
    let model = table(&STAIRS, RightEndpoint, Reject);
    assert_eq!(changes(&model, 0.0, 10.0), [1.0, 3.0]);
    assert_eq!(sides(&model, 1.0), [2.0, 2.0, 5.0]);
    assert_eq!(sides(&model, 3.0), [5.0, 5.0, 7.0]);
    assert_eq!(sides(&model, 1.5), [5.0, 5.0, 5.0]);
}

#[test]
fn only_changes_inside_the_study_count() {
    let left = table(&STAIRS, LeftEndpoint, Reject);
    assert_eq!(changes(&left, 1.0, 2.0), [2.0]);
    let right = table(&STAIRS, RightEndpoint, Reject);
    assert_eq!(changes(&right, 1.0, 3.0), [3.0]);
}

#[test]
fn a_table_that_ends_beside_a_load_changes_at_its_ends() {
    let on = [(1.0, 4.0), (3.0, 6.0)];
    let model = table(&on, Linear, Zero);
    assert_eq!(changes(&model, 0.0, 10.0), [1.0, 3.0]);
    assert_eq!(sides(&model, 1.0), [0.0, 4.0, 4.0]);
    assert_eq!(sides(&model, 3.0), [6.0, 6.0, 0.0]);
    assert!(changes(&table(&on, Linear, HoldEndpoint), 0.0, 10.0).is_empty());
    assert!(changes(&table(&on, Linear, Zero), 1.0, 2.5).is_empty());
}

#[test]
fn a_table_that_never_jumps_adds_no_time() {
    let constant = [(0.0, 4.0), (1.0, 4.0), (2.0, 4.0)];
    let pulse = [(0.0, 0.0), (1.0, 4.0), (2.0, 0.0)];
    for model in [
        table(&constant, LeftEndpoint, Reject),
        table(&constant, RightEndpoint, HoldEndpoint),
        table(&pulse, Linear, Zero),
        table(&STAIRS, Linear, Reject),
    ] {
        assert!(changes(&model, 0.0, 10.0).is_empty());
    }
}

#[test]
fn a_written_jump_keeps_its_own_values_in_every_table() {
    let mut model = jump_force_model(SignalPointContinuity::Right);
    for interpolation in [Linear, LeftEndpoint, RightEndpoint] {
        set_table_policy(&mut model, interpolation, Reject);
        assert_eq!(sides(&model, 0.5), [10.0, 30.0, 30.0]);
        let step = &model.sequence.steps[0];
        assert_eq!(
            written_time_breakpoints(&model, step, 0.0, 1.0).unwrap(),
            [0.5]
        );
    }
}

#[test]
fn a_change_that_misses_the_sampled_time_by_rounding_keeps_its_sides() {
    let time: f64 = 0.3;
    let stairs = [(0.0, 1.0), (time, 2.0), (1.0, 3.0)];
    for sampled in [time.next_down(), time, time.next_up()] {
        let [left, _, right] = sides(&table(&stairs, LeftEndpoint, Reject), sampled);
        assert_eq!([left, right], [1.0, 2.0]);
        let ended = table(&stairs[..2], Linear, Zero);
        let [left, _, right] = sides(&ended, sampled);
        assert_eq!([left, right], [2.0, 0.0]);
    }
}

#[test]
fn a_transient_starts_with_the_value_after_a_change_at_its_start() {
    let start = |model: &AnalysisModel| {
        let point = transient_start(model, &model.sequence.steps[0], 0.0).unwrap();
        (point, force_x(model, point))
    };
    let after = ExcitationSamplePoint::TimeSeconds {
        value: 0.0,
        approach: SignalSampleApproach::RightLimit,
    };
    assert_eq!(start(&table(&STAIRS, RightEndpoint, Reject)), (after, 2.0));
    let ended = table(&[(-1.0, 4.0), (0.0, 4.0)], Linear, Zero);
    assert_eq!(start(&ended), (after, 0.0));
    let at = ExcitationSamplePoint::time(0.0);
    assert_eq!(start(&table(&STAIRS, LeftEndpoint, Reject)), (at, 1.0));
    assert_eq!(start(&table(&STAIRS, Linear, Zero)), (at, 1.0));
}
