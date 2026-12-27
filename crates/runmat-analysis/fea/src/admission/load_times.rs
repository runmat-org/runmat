//! What the time steps of a study make of its loads: a load whose jumps add many steps, and a
//! load that rises far between two steps, where the solve never sees it. Both are notices. They
//! change no step and no value.
use runmat_analysis_core::{
    AnalysisProcedure, AuthoredBoundaryKind, CoupledPhysicsFamily, ExcitationCaseId,
    IndependentDomain, PhysicalSignal, PhysicsFamily, PrescribedValue, ProcedureStep,
    RealizedStudy, SignalId, StepObjectRef,
};
use runmat_types::physical::{
    display_quantity, parse_unit_expression, quantity_text, DynamicDimension, QuantityKind,
};
use runmat_types::PhysicalDimension;

use crate::excitation::{
    case_is_active, range, same_time, signal_breakpoints, signal_jumps, signal_traces,
    ProcedureTimeGrid, ProcedureTimeSchedule, SignalTrace,
};
use crate::pipeline::required_bounded_time_history_samples;
use crate::solve::transient::{canonical_transient_schedule, canonical_transient_step_boundaries};

pub const LOAD_ADDS_TIME_STEPS_CODE: &str = "fea.admission.load_adds_time_steps";
pub const LOAD_PEAK_MISSED_CODE: &str = "fea.admission.load_peak_missed";

/// A load that adds no more steps than this is not reported.
const UNREPORTED_STEPS: usize = 50;
/// A peak is reported when it goes this many times further beyond the values at the steps than
/// those values lie apart. A noisy signal scatters as much at the steps as between them, so it
/// stays below; a pulse between two steps of a quiet load is far above.
const EXCESS_OVER_USED_RANGE: f64 = 3.0;
/// A shortfall below this share of the load is not reported, so that the last digit of a recorded
/// constant load isn't taken for a pulse.
const UNREPORTED_SHORTFALL: f64 = 0.01;

/// Something to know about one load of a transient study.
#[derive(Debug, Clone, PartialEq)]
pub enum LoadTimeNotice {
    /// The load jumps at `changes` times that are no time step otherwise.
    AddsSteps { load: String, changes: usize },
    /// The load goes far beyond the values at the time steps between two of them.
    PeakMissed {
        load: String,
        dimension: PhysicalDimension,
        /// The value the load reaches, in SI units.
        peak: f64,
        time_s: f64,
        /// The value at a time step that comes closest to the peak, in SI units.
        used: f64,
        /// A time step that includes the peak.
        time_step_s: f64,
    },
}

impl LoadTimeNotice {
    pub fn code(&self) -> &'static str {
        match self {
            Self::AddsSteps { .. } => LOAD_ADDS_TIME_STEPS_CODE,
            Self::PeakMissed { .. } => LOAD_PEAK_MISSED_CODE,
        }
    }

    /// The name of the load in the study.
    pub fn load(&self) -> &str {
        match self {
            Self::AddsSteps { load, .. } | Self::PeakMissed { load, .. } => load,
        }
    }

    /// The notice with its values in the units that `unit_of` gives for a dimension.
    pub fn message(&self, unit_of: impl Fn(PhysicalDimension) -> Option<String>) -> String {
        let text = |value: f64, dimension: PhysicalDimension| {
            let unit = unit_of(dimension);
            unit.as_deref()
                .and_then(|unit| {
                    let shown = parse_unit_expression(unit)
                        .ok()?
                        .from_canonical(value)
                        .ok()?;
                    Some(quantity_text(shown, unit))
                })
                .or_else(|| {
                    let dimension = DynamicDimension::try_new(dimension, None).ok()?;
                    Some(display_quantity(value, dimension))
                })
                .unwrap_or_else(|| quantity_text(value, ""))
        };
        match self {
            Self::AddsSteps { load, changes } => format!(
                "Load `{load}` changes suddenly {changes} times. The run adds a time step at each \
                 change, so it can take much longer and use more memory and disk space."
            ),
            Self::PeakMissed {
                load,
                dimension,
                peak,
                time_s,
                used,
                time_step_s,
            } => {
                let time = QuantityKind::Time.dimension();
                format!(
                    "Load `{load}` reaches {} at {}, but the chosen time steps miss it: the {} \
                     value they use is {}. Use a time step of {} or less to include it.",
                    text(*peak, *dimension),
                    text(*time_s, time),
                    if peak > used { "largest" } else { "smallest" },
                    text(*used, *dimension),
                    text(*time_step_s, time)
                )
            }
        }
    }
}

/// The notices for the loads of `realized`, at most one of each kind per load.
pub fn load_time_notices(realized: &RealizedStudy) -> Vec<LoadTimeNotice> {
    let mut findings = Vec::<LoadFinding>::new();
    for step in &realized.sequence.steps {
        let loads = active_loads(realized, step);
        let Some(times) = StepTimes::of(realized, step, &loads) else {
            continue;
        };
        for (load, signal) in loads {
            let index = findings
                .iter()
                .position(|finding| finding.load == load)
                .unwrap_or_else(|| {
                    findings.push(LoadFinding {
                        load: load.into(),
                        changes: 0,
                        missed: None,
                    });
                    findings.len() - 1
                });
            let finding = &mut findings[index];
            finding.changes += times.added_by(signal);
            for missed in signal_traces(signal, times.start_s, times.end_s)
                .iter()
                .filter_map(|trace| times.missed_peak(trace))
            {
                if finding
                    .missed
                    .as_ref()
                    .is_none_or(|(_, other)| missed.shortfall() > other.shortfall())
                {
                    finding.missed = Some((signal.quantity().dimension(), missed));
                }
            }
        }
    }
    findings
        .into_iter()
        .flat_map(LoadFinding::notices)
        .collect()
}

struct LoadFinding {
    load: String,
    changes: usize,
    missed: Option<(PhysicalDimension, MissedPeak)>,
}

impl LoadFinding {
    fn notices(self) -> impl Iterator<Item = LoadTimeNotice> {
        // The study writes `heater`; its identifier is `excitation.heater` or `load.heater`.
        let load = match self.load.split_once('.') {
            Some((_, name)) => name.to_owned(),
            None => self.load,
        };
        let adds = (self.changes > UNREPORTED_STEPS).then(|| LoadTimeNotice::AddsSteps {
            load: load.clone(),
            changes: self.changes,
        });
        let missed = self
            .missed
            .map(|(dimension, missed)| LoadTimeNotice::PeakMissed {
                load,
                dimension,
                peak: missed.peak,
                time_s: missed.time_s,
                used: missed.used,
                time_step_s: missed.time_step_s,
            });
        adds.into_iter().chain(missed)
    }
}

struct MissedPeak {
    peak: f64,
    time_s: f64,
    used: f64,
    time_step_s: f64,
}

impl MissedPeak {
    fn shortfall(&self) -> f64 {
        (self.peak - self.used).abs()
    }
}

/// The loads that act in `step` and follow a signal, with the name each has in the study.
fn active_loads<'a>(
    realized: &'a RealizedStudy,
    step: &ProcedureStep,
) -> Vec<(&'a str, &'a PhysicalSignal)> {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    let step_id = step.step_id.as_str();
    let cases = models()
        .flat_map(|model| &model.excitation_cases)
        .filter(|case| {
            case_is_active(&case.activation, Some(step_id))
                && step
                    .excitation_case_selection
                    .includes(&ExcitationCaseId(case.case_id.clone()))
        })
        .collect::<Vec<_>>();
    let excitations = models()
        .flat_map(|model| &model.excitations)
        .filter(|load| {
            let id = &load.excitation_id;
            cases.iter().any(|case| case.excitation_ids.contains(id))
                && step.object_is_active(&StepObjectRef::Excitation(id.clone()))
                && (load.active_step_ids.is_empty()
                    || load.active_step_ids.iter().any(|active| active == step_id))
        })
        .map(|load| (load.excitation_id.as_str(), &load.signal_id));
    let boundaries = models()
        .flat_map(|model| &model.boundaries)
        .filter(|load| step.object_is_active(&StepObjectRef::Boundary(load.boundary_id.clone())))
        .filter_map(|load| Some((load.boundary_id.as_str(), boundary_signal(&load.kind)?)));
    excitations
        .chain(boundaries)
        .filter_map(|(load, id)| {
            models()
                .flat_map(|model| &model.signals)
                .find(|signal| signal.signal_id() == id)
                .map(|signal| (load, signal))
        })
        .collect()
}

fn boundary_signal(kind: &AuthoredBoundaryKind) -> Option<&SignalId> {
    fn signal<T>(value: &PrescribedValue<T>) -> Option<&SignalId> {
        match value {
            PrescribedValue::Signal(id) => Some(id),
            PrescribedValue::Constant(_) => None,
        }
    }
    match kind {
        AuthoredBoundaryKind::StructuralPressure { value }
        | AuthoredBoundaryKind::FluidOutletPressure { value } => signal(value),
        AuthoredBoundaryKind::ThermalHeatFlux { value } => signal(value),
        AuthoredBoundaryKind::ThermalConvection {
            ambient_temperature,
            ..
        }
        | AuthoredBoundaryKind::ThermalRadiation {
            ambient_temperature,
            ..
        } => signal(ambient_temperature),
        _ => None,
    }
}

/// How the solver of a step places its times.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    /// Steps of the chosen length, counted again from every jump.
    Restarted,
    /// The chosen times and the jumps. A flow takes only the written jumps of a table.
    Joined { written_only: bool },
    /// The chosen times alone.
    Fixed,
}

impl Placement {
    fn of(step: &ProcedureStep) -> Option<Self> {
        if step.procedure != AnalysisProcedure::TransientResponse {
            return None;
        }
        match step.family {
            PhysicsFamily::Structural => Some(Self::Restarted),
            PhysicsFamily::Thermal
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal) => Some(Self::Joined {
                written_only: false,
            }),
            PhysicsFamily::Fluid => Some(Self::Joined { written_only: true }),
            PhysicsFamily::Acoustic => Some(Self::Fixed),
            _ => None,
        }
    }

    fn written_only(self) -> bool {
        self == Self::Joined { written_only: true }
    }
}

/// The times one step of a study is solved at.
struct StepTimes {
    placement: Placement,
    start_s: f64,
    end_s: f64,
    /// The times that are there without any jump: the chosen steps and the requested outputs.
    chosen_s: Vec<f64>,
    solved_s: Vec<f64>,
}

impl StepTimes {
    /// `None` when the steps are not known before the run, or the run refuses them itself.
    fn of(
        realized: &RealizedStudy,
        step: &ProcedureStep,
        loads: &[(&str, &PhysicalSignal)],
    ) -> Option<Self> {
        let placement = Placement::of(step)?;
        let IndependentDomain::TimeSeconds { interval_count, .. } = step.independent_domain else {
            return None;
        };
        let maximum = step.accuracy.resources.maximum_samples;
        if loads.is_empty() || interval_count >= maximum {
            return None;
        }
        let grid = ProcedureTimeGrid::from_interval_count(step, interval_count).ok()?;
        let (start_s, end_s) = (grid.start_s(), grid.end_s());
        let mut required = required_bounded_time_history_samples(step, maximum).ok()?;
        let mut events = Vec::new();
        if placement != Placement::Fixed {
            // Signals that act on no load, such as a prescribed motion, can add times too.
            for signal in std::iter::once(&realized.model)
                .chain(&realized.included_models)
                .flat_map(|model| &model.signals)
            {
                events.extend(signal_breakpoints(
                    signal,
                    start_s,
                    end_s,
                    placement.written_only(),
                ));
                let is_load = loads
                    .iter()
                    .any(|(_, load)| load.signal_id() == signal.signal_id());
                if placement == Placement::Restarted && !is_load {
                    required.extend(
                        signal_traces(signal, start_s, end_s)
                            .iter()
                            .flat_map(SignalTrace::times_s)
                            .filter(|time| *time >= start_s && *time <= end_s),
                    );
                }
            }
        }
        for times in [&mut events, &mut required] {
            times.sort_unstable_by(f64::total_cmp);
            times.dedup();
        }
        let solved_s = match placement {
            Placement::Restarted => {
                let boundaries =
                    canonical_transient_step_boundaries(&events, &required, start_s, end_s).ok()?;
                canonical_transient_schedule(interval_count, start_s, end_s, &boundaries)
                    .ok()?
                    .points
                    .iter()
                    .map(|point| point.time_s.canonical_value())
                    .collect()
            }
            Placement::Joined { .. } | Placement::Fixed => {
                ProcedureTimeSchedule::merge(grid.points_s(), &events, &required, maximum)
                    .ok()?
                    .points_s()
                    .to_vec()
            }
        };
        let mut chosen_s = grid.into_points_s();
        chosen_s.extend(required);
        chosen_s.sort_unstable_by(f64::total_cmp);
        Some(Self {
            placement,
            start_s,
            end_s,
            chosen_s,
            solved_s,
        })
    }

    /// How many jumps of `signal` are no time of the step otherwise.
    fn added_by(&self, signal: &PhysicalSignal) -> usize {
        if self.placement == Placement::Fixed {
            return 0;
        }
        let scale_s = self.start_s.abs().max(self.end_s.abs());
        signal_jumps(
            signal,
            self.start_s,
            self.end_s,
            self.placement.written_only(),
        )
        .into_iter()
        .filter(|jump| {
            let after = self.chosen_s.partition_point(|time| time < jump);
            let near = after.saturating_sub(1)..self.chosen_s.len().min(after + 1);
            !self.chosen_s[near]
                .iter()
                .any(|time| same_time(*time, *jump, scale_s))
        })
        .count()
    }

    /// The highest or lowest value of `trace`, if it lies far outside the values at the steps.
    fn missed_peak(&self, trace: &SignalTrace) -> Option<MissedPeak> {
        let [low, high] = range(
            self.solved_s
                .iter()
                .filter_map(|time| trace.range_at(*time))
                .flatten(),
        );
        if low > high {
            return None;
        }
        let above = |trace: &SignalTrace, used: f64| {
            let (time_s, peak) = trace.peak(self.start_s, self.end_s)?;
            let excess = peak - used;
            let reported = excess > EXCESS_OVER_USED_RANGE * (high - low)
                && excess > UNREPORTED_SHORTFALL * peak.abs().max(used.abs());
            // Steps as long as the upper half of the peak always include a time inside it.
            let time_step_s = rounded_down(trace.time_above(used + 0.5 * excess, time_s));
            (reported && time_step_s > 0.0).then_some(MissedPeak {
                peak,
                time_s,
                used,
                time_step_s,
            })
        };
        let largest = above(trace, high);
        let smallest = above(&trace.negated(), -low).map(|missed| MissedPeak {
            peak: -missed.peak,
            used: -missed.used,
            ..missed
        });
        match (largest, smallest) {
            (Some(largest), Some(smallest)) if smallest.shortfall() > largest.shortfall() => {
                Some(smallest)
            }
            (largest, smallest) => largest.or(smallest),
        }
    }
}

/// `value` with two significant digits, not above it apart from rounding.
fn rounded_down(value: f64) -> f64 {
    if !(value.is_finite() && value > 0.0) {
        return 0.0;
    }
    let digit = value.log10().floor() as i32 - 1;
    let kept = (value * 10f64.powi(-digit) * (1.0 + 1e-9)).floor();
    format!("{kept}e{digit}").parse().unwrap_or(0.0)
}

#[cfg(test)]
#[path = "load_times/tests.rs"]
mod tests;
