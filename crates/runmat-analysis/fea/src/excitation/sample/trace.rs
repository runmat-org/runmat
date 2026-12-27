//! The whole course of a signal over time, for questions that single samples can't answer: how
//! far it goes, and for how long.
use super::*;
use runmat_analysis_core::{SignalValue, StandardWaveform, StandardWaveformKind, TabulatedSignal};
use std::f64::consts::{FRAC_PI_2, PI};

/// Straight lines per half wave of a sine. An even number keeps the peak a point of the trace.
const LINES_PER_HALF_WAVE: usize = 32;

/// One component of a signal as straight lines between points in time order. A jump is two points
/// at one time.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SignalTrace {
    points: Vec<(f64, f64)>,
    /// The constant value before and after the points, if the signal has one there.
    outside: [Option<f64>; 2],
}

/// The trace of each component of a table over time or of a waveform; nothing for a signal that
/// is constant or doesn't vary over time.
pub(crate) fn signal_traces(signal: &PhysicalSignal, start_s: f64, end_s: f64) -> Vec<SignalTrace> {
    with_signal!(signal, signal => match &signal.representation {
        SignalRepresentation::Tabulated(table)
            if table.domain == TabulatedSignalDomain::TimeSeconds =>
        {
            table_traces(table, |value| value.canonical_value())
        }
        SignalRepresentation::Waveform(waveform) => {
            waveform_traces(waveform, start_s, end_s, |value| value.canonical_value())
        }
        _ => Vec::new(),
    })
}

fn table_traces<Q>(table: &TabulatedSignal<Q>, component: impl Fn(&Q) -> f64) -> Vec<SignalTrace> {
    let knots = &table.knots;
    let mut points = Vec::<Vec<(f64, f64)>>::new();
    for (index, knot) in knots.iter().enumerate() {
        for side in [
            left_limit(knots, index, table.interpolation),
            point_ordinate(knot),
            right_limit(knots, index, table.interpolation),
        ] {
            let values = components(real_part(side), &component);
            points.resize_with(values.len().max(points.len()), Vec::new);
            for (trace, value) in points.iter_mut().zip(values) {
                if trace.last() != Some(&(knot.abscissa, value)) {
                    trace.push((knot.abscissa, value));
                }
            }
        }
    }
    points
        .into_iter()
        .map(|points| {
            let ends = [points.first(), points.last()];
            SignalTrace {
                outside: ends.map(|end| match table.extrapolation {
                    SignalExtrapolation::Reject => None,
                    SignalExtrapolation::HoldEndpoint => end.map(|point| point.1),
                    SignalExtrapolation::Zero => Some(0.0),
                }),
                points,
            }
        })
        .collect()
}

fn waveform_traces<Q>(
    waveform: &StandardWaveform<Q>,
    start_s: f64,
    end_s: f64,
    component: impl Fn(&Q) -> f64,
) -> Vec<SignalTrace> {
    let gains = gain_trace(waveform, start_s, end_s);
    let offsets = waveform
        .offset
        .as_ref()
        .map(|offset| components(offset, &component))
        .unwrap_or_default();
    components(&waveform.amplitude, &component)
        .into_iter()
        .enumerate()
        .map(|(index, amplitude)| {
            let value = |gain: f64| amplitude * gain + offsets.get(index).copied().unwrap_or(0.0);
            SignalTrace {
                points: gains
                    .iter()
                    .map(|(time, gain)| (*time, value(*gain)))
                    .collect(),
                outside: [Some(value(0.0)), gains.last().map(|(_, gain)| value(*gain))],
            }
        })
        .collect()
}

fn gain_trace<Q>(waveform: &StandardWaveform<Q>, start_s: f64, end_s: f64) -> Vec<(f64, f64)> {
    let begin = waveform.start_seconds.canonical_value();
    let duration = waveform
        .duration_seconds
        .map(|duration| duration.canonical_value());
    let finish = duration.map_or(end_s, |duration| begin + duration);
    match waveform.kind {
        StandardWaveformKind::Step => vec![(begin, 0.0), (begin, 1.0)],
        StandardWaveformKind::Ramp => vec![(begin, 0.0), (finish, 1.0)],
        StandardWaveformKind::TriangularPulse => {
            vec![(begin, 0.0), (0.5 * (begin + finish), 1.0), (finish, 0.0)]
        }
        StandardWaveformKind::RectangularPulse => {
            let fall = begin + (finish - begin) * waveform.duty_cycle.unwrap_or(0.0);
            vec![(begin, 0.0), (begin, 1.0), (fall, 1.0), (fall, 0.0)]
        }
        StandardWaveformKind::HalfSinePulse => (0..=LINES_PER_HALF_WAVE)
            .map(|line| line as f64 / LINES_PER_HALF_WAVE as f64)
            .map(|part| (begin + part * (finish - begin), (PI * part).sin()))
            .collect(),
        StandardWaveformKind::Sine => {
            let rate = waveform
                .frequency_hz
                .map_or(0.0, |frequency| 2.0 * PI * frequency.canonical_value());
            let phase = waveform.phase_radians.canonical_value();
            let first = begin.max(start_s);
            // Every full wave is like the first one, so one and a half of them show each peak.
            let last = finish.min(end_s).min(first + 3.0 * PI / rate);
            if !(rate > 0.0 && last > first && last.is_finite()) {
                return Vec::new();
            }
            let gain = |time: f64| (rate * (time - begin) + phase).sin();
            let line = FRAC_PI_2 / (LINES_PER_HALF_WAVE / 2) as f64;
            let next = ((rate * (first - begin) + phase) / line).ceil();
            let mut points = vec![(first, gain(first))];
            points.extend(
                (0..=3 * LINES_PER_HALF_WAVE)
                    .map(|index| begin + ((next + index as f64) * line - phase) / rate)
                    .filter(|time| *time > first && *time < last)
                    .map(|time| (time, gain(time))),
            );
            points.push((last, gain(last)));
            points
        }
    }
}

fn real_part<Q>(ordinate: &SignalOrdinate<Q>) -> &SignalValue<Q> {
    match ordinate {
        SignalOrdinate::Real(value) => value,
        SignalOrdinate::Complex { real, .. } => real,
    }
}

fn components<Q>(value: &SignalValue<Q>, component: &impl Fn(&Q) -> f64) -> Vec<f64> {
    match value {
        SignalValue::Scalar(value) => vec![component(value)],
        SignalValue::Vector3(values) => values.iter().map(component).collect(),
        SignalValue::Tensor { values, .. } => values.iter().map(component).collect(),
    }
}

impl SignalTrace {
    pub(crate) fn times_s(&self) -> impl Iterator<Item = f64> + '_ {
        self.points.iter().map(|point| point.0)
    }

    /// The smallest and largest of the values on both sides of `time_s`.
    pub(crate) fn range_at(&self, time_s: f64) -> Option<[f64; 2]> {
        let after = self.points.partition_point(|point| point.0 < time_s);
        let at = &self.points[after..];
        let at = &at[..at.partition_point(|point| point.0 <= time_s)];
        if !at.is_empty() {
            return Some(range(at.iter().map(|point| point.1)));
        }
        let value = match (after.checked_sub(1), self.points.get(after)) {
            (Some(before), Some(next)) => {
                let last = self.points[before];
                last.1 + (next.1 - last.1) * ((time_s - last.0) / (next.0 - last.0))
            }
            (None, _) => self.outside[0]?,
            (Some(_), None) => self.outside[1]?,
        };
        Some([value, value])
    }

    /// The first time between `start_s` and `end_s` at which the trace is highest, with its value.
    pub(crate) fn peak(&self, start_s: f64, end_s: f64) -> Option<(f64, f64)> {
        self.points
            .iter()
            .filter(|point| point.0 >= start_s && point.0 <= end_s)
            .copied()
            .reduce(|best, point| if point.1 > best.1 { point } else { best })
    }

    /// How long the trace stays above `level` around `time_s`.
    pub(crate) fn time_above(&self, level: f64, time_s: f64) -> f64 {
        let crossing = |inside: (f64, f64), outside: (f64, f64)| {
            inside.0 + (outside.0 - inside.0) * ((inside.1 - level) / (inside.1 - outside.1))
        };
        let reach = |points: &mut dyn Iterator<Item = &(f64, f64)>| {
            let mut last = None;
            for point in points {
                match last {
                    Some(inside) if point.1 <= level => return crossing(inside, *point),
                    None if point.1 <= level => continue,
                    _ => last = Some(*point),
                }
            }
            last.map_or(time_s, |point| point.0)
        };
        let split = self.points.partition_point(|point| point.0 < time_s);
        let upto = self.points.partition_point(|point| point.0 <= time_s);
        reach(&mut self.points[split..].iter()) - reach(&mut self.points[..upto].iter().rev())
    }

    /// The same trace with the opposite sign, whose peak is the lowest value.
    pub(crate) fn negated(&self) -> Self {
        Self {
            points: self
                .points
                .iter()
                .map(|point| (point.0, -point.1))
                .collect(),
            outside: self.outside.map(|value| value.map(|value| -value)),
        }
    }
}

/// The smallest and largest of `values`.
pub(crate) fn range(values: impl Iterator<Item = f64>) -> [f64; 2] {
    values.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], value| {
        [low.min(value), high.max(value)]
    })
}
