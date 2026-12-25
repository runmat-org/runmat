//! The time points of a coupled electrothermal solve.
use runmat_analysis_core::AnalysisModel;

use crate::execution::{AnalysisExecutionError, AnalysisExecutionResult, ThermalWorkload};
use crate::planning::resource::ResourcePlanningError;
use crate::FeaRunError;

/// The thermal schedule and every jump of an active electrical signal.
pub(super) struct CoupledSchedule {
    pub(super) points_s: Vec<f64>,
    /// First and last jump at each time point. They differ from the point and from each other
    /// only when authored times that the schedule reads as one are not equal to the last bit.
    pub(super) jumps_s: Vec<Option<(f64, f64)>>,
}

impl CoupledSchedule {
    pub(super) fn derive(
        electrical_model: &AnalysisModel,
        thermal_template: &ThermalWorkload,
    ) -> AnalysisExecutionResult<Self> {
        let thermal = thermal_template.solve_schedule().map_err(invalid)?;
        let (start_s, end_s) = match thermal.points_s() {
            [start, .., end] => (*start, *end),
            points => return Ok(Self::without_jumps(points)),
        };
        let jumps = crate::excitation::time_jumps(
            electrical_model,
            &electrical_model.sequence.steps[0],
            start_s,
            end_s,
        )
        .map_err(invalid)?;
        if jumps.is_empty() {
            return Ok(Self::without_jumps(thermal.points_s()));
        }
        let schedule = thermal_template
            .solve_schedule_with_source_events(&jumps)
            .map_err(schedule_error)?;
        let mut result = Self::without_jumps(schedule.points_s());
        for jump in jumps {
            let nearest = nearest_index(&result.points_s, jump);
            let first = result.jumps_s[nearest].map_or(jump, |(first, _)| first);
            result.jumps_s[nearest] = Some((first, jump));
        }
        Ok(result)
    }

    fn without_jumps(points_s: &[f64]) -> Self {
        Self {
            points_s: points_s.to_vec(),
            jumps_s: vec![None; points_s.len()],
        }
    }
}

fn nearest_index(points_s: &[f64], time_s: f64) -> usize {
    let after = points_s
        .partition_point(|point| *point < time_s)
        .min(points_s.len() - 1);
    let before = after.saturating_sub(1);
    if time_s - points_s[before] < points_s[after] - time_s {
        before
    } else {
        after
    }
}

fn schedule_error(error: FeaRunError) -> AnalysisExecutionError {
    match error {
        FeaRunError::Resource(ResourcePlanningError::AccuracyCeiling {
            resource: crate::execution::THERMAL_SOLVE_SAMPLES,
            maximum,
            ..
        }) => invalid(format!(
            "the time steps and the times at which a voltage or current jumps need more than the {maximum} time points this analysis may use; use a larger time_step"
        )),
        error => invalid(error),
    }
}

fn invalid(message: impl std::fmt::Display) -> AnalysisExecutionError {
    AnalysisExecutionError::Invalid(message.to_string())
}

#[cfg(test)]
#[path = "tests/schedule.rs"]
mod tests;
