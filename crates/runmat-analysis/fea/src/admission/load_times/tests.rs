use super::*;
use crate::fixtures::{fixture_model, FixtureId};
use runmat_analysis_core::{
    Force, SignalExtrapolation, SignalInterpolation, SignalKnot, SignalOrdinate,
    SignalRepresentation, SignalValue, TabulatedSignal, TabulatedSignalDomain,
};

/// A table whose first component has `samples`, with straight lines between them.
fn table(samples: impl IntoIterator<Item = (f64, f64)>) -> PhysicalSignal {
    let mut signal = fixture_model(FixtureId::CantileverLinearStatic)
        .signals
        .remove(0);
    let PhysicalSignal::Force(force) = &mut signal else {
        panic!("the cantilever carries a force");
    };
    force.representation = SignalRepresentation::Tabulated(TabulatedSignal {
        domain: TabulatedSignalDomain::TimeSeconds,
        knots: samples
            .into_iter()
            .map(|(time, value)| {
                let value = SignalValue::Vector3([value, 0.0, 0.0].map(Force::new));
                SignalKnot::continuous(time, SignalOrdinate::Real(value))
            })
            .collect(),
        interpolation: SignalInterpolation::Linear,
        extrapolation: SignalExtrapolation::Reject,
    });
    signal
}

/// What `count` equal steps from 0 s to 1 s miss of `signal`: peak, its time, the closest value
/// they use and the advised step.
fn missed(signal: &PhysicalSignal, count: usize) -> Option<(f64, f64, f64, f64)> {
    let times = (0..=count)
        .map(|step| step as f64 / count as f64)
        .collect::<Vec<_>>();
    let steps = StepTimes {
        placement: Placement::Fixed,
        start_s: 0.0,
        end_s: 1.0,
        chosen_s: times.clone(),
        solved_s: times,
    };
    let mut found = signal_traces(signal, 0.0, 1.0)
        .iter()
        .filter_map(|trace| steps.missed_peak(trace))
        .map(|missed| (missed.peak, missed.time_s, missed.used, missed.time_step_s))
        .collect::<Vec<_>>();
    assert!(found.len() <= 1, "only the first component varies");
    found.pop()
}

/// 10,000 numbers between -1 and 1 that follow no pattern.
fn noise() -> impl Iterator<Item = f64> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    std::iter::repeat_with(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    })
    .take(10_000)
}

fn recorded(values: impl Iterator<Item = f64>) -> PhysicalSignal {
    table(
        values
            .enumerate()
            .map(|(index, value)| (index as f64 / 9_999.0, value)),
    )
}

#[test]
fn a_pulse_between_two_steps_is_missed_from_zero_and_on_a_level() {
    for level in [0.0, 500.0, 5_000.0] {
        let signal = table([
            (0.0, level),
            (0.24, level),
            (0.25, level + 500.0),
            (0.26, level),
            (1.0, level),
        ]);
        let found = missed(&signal, 10);
        assert_eq!(found, Some((level + 500.0, 0.25, level, 0.01)));
        assert_eq!(missed(&signal, 100), None, "a step ends on the peak");
    }
}

#[test]
fn the_advised_step_includes_the_pulse() {
    // The peak lies at 0.2437, on no step of any length tried here.
    let signal = table([
        (0.0, 0.0),
        (0.2307, 0.0),
        (0.2437, 500.0),
        (0.2611, 0.0),
        (1.0, 0.0),
    ]);
    let (.., step) = missed(&signal, 10).unwrap();
    assert_eq!(step, 0.015);
    let count = (1.0 / step).ceil() as usize;
    for count in count..count + 200 {
        assert_eq!(missed(&signal, count), None, "{count} steps");
    }
}

#[test]
fn of_a_pulse_up_and_one_down_the_larger_one_is_named() {
    let both = |up: f64, down: f64| {
        table([
            (0.0, 0.0),
            (0.24, 0.0),
            (0.25, up),
            (0.26, 0.0),
            (0.64, 0.0),
            (0.65, down),
            (0.66, 0.0),
            (1.0, 0.0),
        ])
    };
    let peak = |signal| missed(&signal, 10).map(|found| (found.0, found.1));
    assert_eq!(peak(both(500.0, -500.0)), Some((500.0, 0.25)));
    assert_eq!(peak(both(500.0, -600.0)), Some((-600.0, 0.65)));
    assert_eq!(peak(both(0.0, -500.0)), Some((-500.0, 0.65)));
}

#[test]
fn noise_alone_is_not_missed() {
    for steps in [10, 20, 50, 100, 300, 1_000] {
        for (scale, level) in [(1.0, 0.0), (1.0, 5.0), (200.0, 0.0)] {
            let signal = recorded(noise().map(|value| level + scale * value));
            assert_eq!(missed(&signal, steps), None, "{steps} steps");
        }
        let one_sided = recorded(noise().map(f64::abs));
        assert_eq!(missed(&one_sided, steps), None, "{steps} steps");
    }
}

#[test]
fn a_pulse_stands_out_of_noise_that_is_much_smaller() {
    let spike = |index: usize| {
        if (2_495..2_505).contains(&index) {
            1.0
        } else {
            0.0
        }
    };
    let signal = recorded(
        noise()
            .enumerate()
            .map(|(index, value)| 0.05 * value + spike(index)),
    );
    let (peak, time, used, _) = missed(&signal, 10).unwrap();
    assert!(peak > 0.95 && used < 0.05, "{peak} {used}");
    assert!((time - 0.25).abs() < 1.0e-3, "{time}");
}

#[test]
fn a_slow_curve_with_few_steps_is_not_missed() {
    for steps in [3, 5, 10] {
        let slow =
            recorded((0..10_000).map(|i| (std::f64::consts::PI * f64::from(i) / 9_999.0).sin()));
        assert_eq!(missed(&slow, steps), None, "{steps} steps");
    }
}

#[test]
fn the_last_digit_of_a_constant_record_is_not_a_pulse() {
    let blip = |height: f64| {
        table([
            (0.0, 100.0),
            (0.24, 100.0),
            (0.25, 100.0 + height),
            (0.26, 100.0),
            (1.0, 100.0),
        ])
    };
    assert_eq!(missed(&blip(0.9), 10), None);
    assert!(missed(&blip(1.1), 10).is_some());
}

#[test]
fn an_advised_step_has_two_digits_and_never_grows() {
    for (value, rounded) in [
        (0.02, 0.02),
        (0.1 * 0.2, 0.02),
        (0.019_99, 0.019),
        (2.0e-5, 2.0e-5),
        (1_234.0, 1_200.0),
        (0.0, 0.0),
        (f64::NAN, 0.0),
    ] {
        assert_eq!(rounded_down(value), rounded);
    }
}

#[test]
fn the_notices_read_as_written() {
    let units = |dimension: PhysicalDimension| {
        let time = QuantityKind::Time.dimension() == dimension;
        Some(if time { "ms" } else { "N" }.to_owned())
    };
    let jumps = LoadTimeNotice::AddsSteps {
        load: "push".into(),
        changes: 100,
    };
    assert_eq!(
        jumps.message(units),
        "Load `push` changes suddenly 100 times. The run adds a time step at each change, so it \
         can take much longer and use more memory and disk space."
    );
    let pulse = |peak: f64| LoadTimeNotice::PeakMissed {
        load: "push".into(),
        dimension: QuantityKind::Force.dimension(),
        peak,
        time_s: 2.4e-4,
        used: 0.0,
        time_step_s: 2.0e-5,
    };
    assert_eq!(
        pulse(500.0).message(units),
        "Load `push` reaches 500 N at 0.24 ms, but the chosen time steps miss it: the largest \
         value they use is 0 N. Use a time step of 0.02 ms or less to include it."
    );
    assert_eq!(
        pulse(-500.0).message(units),
        "Load `push` reaches -500 N at 0.24 ms, but the chosen time steps miss it: the smallest \
         value they use is 0 N. Use a time step of 0.02 ms or less to include it."
    );
}
