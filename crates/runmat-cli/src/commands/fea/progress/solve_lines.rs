//! Where a long solve stands: one line per flow step or time step, at a readable pace.
use std::time::{Duration, Instant};

use runmat_analysis_fea::progress::rate::HEARTBEAT_METADATA;
use runmat_analysis_fea::progress::HOST_LOG_METADATA;
use runmat_analysis_fea::{FeaProgressEvent, FeaProgressPhase, FeaProgressStatus};

/// Shortest time between two of these lines, except for the last line of a solve.
const LINE_INTERVAL: Duration = Duration::from_secs(30);

/// The operation whose logged events are flow steps, counted from 1 in each solve.
const FLOW_OPERATION: &str = "fluid_flow";

enum Line {
    Flow(String),
    TimeStep(String),
}

impl Line {
    fn into_text(self) -> String {
        match self {
            Self::Flow(text) | Self::TimeStep(text) => text,
        }
    }
}

/// Decides when a solve's lines are shown. A line that comes too early is held until it is due,
/// a newer one replaces it, or the solve ends.
///
/// A study over time solves the flow at least once per time step. Those solves are parts of one
/// long solve, so their last lines get no exception, and a held time step stays ahead of the
/// flow steps that follow it.
pub(super) struct SolveLines {
    over_time: bool,
    shown_at: Option<Instant>,
    held: Option<Line>,
    flow_step: u64,
}

impl SolveLines {
    pub(super) fn new(over_time: bool) -> Self {
        Self {
            over_time,
            shown_at: None,
            held: None,
            flow_step: 0,
        }
    }

    /// The lines to show for `event`, observed at `now`.
    pub(super) fn observe(&mut self, event: &FeaProgressEvent, now: Instant) -> Vec<String> {
        let mut shown = Vec::new();
        if !event.metadata.contains_key(HEARTBEAT_METADATA) {
            if ends_the_solve(event) {
                shown.extend(self.take_held());
            } else if let Some(text) = self.time_step(event) {
                self.held = Some(Line::TimeStep(text));
            } else if event.operation == FLOW_OPERATION
                && event.metadata.contains_key(HOST_LOG_METADATA)
            {
                let step = event.current.unwrap_or(0);
                if step <= self.flow_step && !self.over_time {
                    shown.extend(self.take_held());
                }
                self.flow_step = step;
                if !matches!(self.held, Some(Line::TimeStep(_))) {
                    self.held = Some(Line::Flow(event.message.clone()));
                }
            }
        }
        if !shown.is_empty() {
            self.shown_at = Some(now);
        }
        let due = self
            .shown_at
            .is_none_or(|at| now.saturating_duration_since(at) >= LINE_INTERVAL);
        if due && self.held.is_some() {
            shown.extend(self.take_held());
            self.shown_at = Some(now);
        }
        shown
    }

    /// The line still held, for a solve that stops without an event.
    pub(super) fn take_held(&mut self) -> Option<String> {
        self.held.take().map(Line::into_text)
    }

    fn time_step(&self, event: &FeaProgressEvent) -> Option<String> {
        if !self.over_time || event.phase != FeaProgressPhase::Solve {
            return None;
        }
        let (step, steps) = match (&event.solver, event.operation.as_str()) {
            (Some(solver), _) if solver.steps.is_some() => (solver.step?, solver.steps?),
            (_, "fea.run_fluid_transient" | "fea.run_fluid_structure_transient") => {
                (event.current?, event.total?)
            }
            // The total counts the time points, one more than the steps between them.
            (_, "fea.run_thermal") if event.status == FeaProgressStatus::Advanced => {
                (event.current?, event.total?.checked_sub(1)?)
            }
            _ => return None,
        };
        Some(format!("Time step {step} of {steps}"))
    }
}

fn ends_the_solve(event: &FeaProgressEvent) -> bool {
    match event.phase {
        FeaProgressPhase::Solve => !matches!(
            event.status,
            FeaProgressStatus::Started | FeaProgressStatus::Advanced
        ),
        FeaProgressPhase::Postprocess
        | FeaProgressPhase::ArtifactPersistence
        | FeaProgressPhase::Complete => true,
        _ => false,
    }
}

#[cfg(test)]
#[path = "solve_lines_tests.rs"]
mod tests;
