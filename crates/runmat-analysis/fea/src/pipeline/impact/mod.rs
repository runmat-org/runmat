//! A `structural impact` study: compiled model and mesh in, histories and fields out.
use runmat_analysis_core::{
    is_same_authored_time, AnalysisField, IndependentDomain, ObservationRequest, ProcedureStep,
    SamplingPolicy,
};
use runmat_meshing_core::SolverMeshArtifact;
use serde::{Deserialize, Serialize};

use crate::{
    contracts::{FeaRunError, StructuralInitialStateEvidence},
    physics::structural::impact::{
        solve, ImpactError, ImpactObserver, ImpactSnapshot, ImpactSummary,
    },
    pipeline::observation_history::{
        evaluate_field_histories, HistoryFieldSeries, HistoryTopology,
    },
    results::{
        field::{
            RecoveredField, RecoveredFieldCatalog, RecoveredFieldEntityDomain,
            RecoveredFieldNumericRepresentation, RecoveredFieldSample,
        },
        observation::{
            evaluate_observations, resolve_observation_plan, ObservationHistory, ObservationLimits,
            ObservationResult, SeriesReductionResult,
        },
    },
    study::CompiledAnalysisStudy,
    topology::AnalysisProjection,
};

mod fields;
mod histories;
mod parts;
mod translate;

pub use fields::field_definition_inventory;
use fields::published_fields;
pub use histories::{
    ImpactBodyHistory, ImpactEnergyHistory, ImpactHistories, ImpactInterfaceHistory,
};

/// Progress of a running impact solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactProgress {
    pub time_s: f64,
    pub end_time_s: f64,
    pub steps: u64,
    pub step_s: f64,
}

/// A finished impact study. Snapshot `i` is the state at `times_s[i]`; node and element values
/// follow the mesh's canonical order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpactStudyResult {
    pub times_s: Vec<f64>,
    /// Published fields of every time, one series per quantity.
    pub series: Vec<ImpactFieldSeries>,
    /// Equivalent plastic strain of every element at every time; empty when no part yields.
    pub equivalent_plastic_strain: Vec<Vec<f64>>,
    /// Contact pressure of every node at every time, Pa.
    pub contact_pressure: Vec<Vec<f64>>,
    pub histories: ImpactHistories,
    pub initial_state: StructuralInitialStateEvidence,
    pub observations: Vec<ObservationResult>,
    pub observation_histories: Vec<ObservationHistory>,
    pub series_reductions: Vec<SeriesReductionResult>,
}

/// One quantity at every output time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpactFieldSeries {
    pub field_id: String,
    pub snapshots: Vec<AnalysisField>,
}

struct Recorder<'a> {
    end_time_s: f64,
    snapshots: Vec<ImpactSnapshot>,
    progress: &'a mut (dyn FnMut(ImpactProgress) + Send),
    cancelled: &'a (dyn Fn() -> bool + Sync),
}

impl ImpactObserver for Recorder<'_> {
    fn cancelled(&self) -> bool {
        (self.cancelled)()
    }

    fn progress(&mut self, time: f64, steps: u64, step: f64) {
        (self.progress)(ImpactProgress {
            time_s: time,
            end_time_s: self.end_time_s,
            steps,
            step_s: step,
        });
    }

    fn snapshot(&mut self, snapshot: ImpactSnapshot) {
        self.snapshots.push(snapshot);
    }
}

fn run_error(error: ImpactError) -> FeaRunError {
    match error {
        ImpactError::Cancelled => FeaRunError::Cancelled,
        ImpactError::Model(message) => FeaRunError::InvalidModel(message),
        other => FeaRunError::Solve(other.to_string()),
    }
}

fn observation_error(error: impl std::fmt::Display) -> FeaRunError {
    FeaRunError::Observation(error.to_string())
}

/// Solves the study's one impact step on the calling thread's CPU pool.
///
/// `progress` is called every few hundred steps and at every output; `cancelled` is asked
/// before every step.
pub fn run_impact_study(
    compiled: &CompiledAnalysisStudy,
    mesh: &SolverMeshArtifact,
    progress: &mut (dyn FnMut(ImpactProgress) + Send),
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<ImpactStudyResult, FeaRunError> {
    let [step] = compiled.model.sequence.steps.as_slice() else {
        return Err(FeaRunError::InvalidModel(
            "an impact study has exactly one analysis".into(),
        ));
    };
    let projection = AnalysisProjection::derive(mesh)
        .map_err(|error| FeaRunError::Assembly(error.to_string()))?;
    let translated = translate::translate(compiled, mesh, &projection, step)?;
    let mut recorder = Recorder {
        end_time_s: translated.controls.end_time,
        snapshots: Vec::with_capacity(translated.controls.output_intervals + 1),
        progress,
        cancelled,
    };
    let summary =
        solve(&translated.model, &translated.controls, &mut recorder).map_err(run_error)?;
    let snapshots = recorder.snapshots;
    finish(translated, step, &projection, snapshots, summary)
}

fn finish(
    translated: translate::TranslatedStudy,
    step: &ProcedureStep,
    projection: &AnalysisProjection,
    mut snapshots: Vec<ImpactSnapshot>,
    summary: ImpactSummary,
) -> Result<ImpactStudyResult, FeaRunError> {
    if let (IndependentDomain::TimeSeconds { end, .. }, Some(last)) =
        (&step.independent_domain, snapshots.last_mut())
    {
        last.time = same_time_in(&[*end], last.time);
    }
    let times_s: Vec<f64> = snapshots.iter().map(|snapshot| snapshot.time).collect();
    let published = published_fields();
    let mut series = Vec::with_capacity(published.len());
    for field in &published {
        let definition = field.definition().map_err(observation_error)?;
        let entities = if field.nodal {
            projection.nodes.len()
        } else {
            projection.elements.len()
        };
        let shape = definition
            .storage_shape(entities)
            .map_err(observation_error)?;
        series.push(ImpactFieldSeries {
            field_id: field.field_id.to_owned(),
            snapshots: snapshots
                .iter()
                .enumerate()
                .map(|(index, snapshot)| {
                    AnalysisField::host_f64(
                        field.field_id,
                        definition.layout().step(index),
                        shape.clone(),
                        (field.values)(snapshot),
                    )
                })
                .collect(),
        });
    }
    let observations = final_observations(step, projection, &series, &times_s)?;
    let evaluated = history_observations(step, projection, &series, &times_s)?;
    let yields = translated
        .model
        .materials
        .iter()
        .any(|material| material.flow.is_some());
    let histories = histories::collect(&translated, &snapshots, &summary);
    let (mut equivalent_plastic_strain, mut contact_pressure) = (Vec::new(), Vec::new());
    for snapshot in snapshots {
        if yields {
            equivalent_plastic_strain.push(snapshot.plastic_strain);
        }
        contact_pressure.push(snapshot.contact_pressure);
    }
    Ok(ImpactStudyResult {
        times_s,
        series,
        equivalent_plastic_strain,
        contact_pressure,
        histories,
        initial_state: translated.initial_state,
        observations,
        observation_histories: evaluated.histories,
        series_reductions: evaluated.series_reductions,
    })
}

/// The entry of `times` that is the same time as `time`, or `time` itself. The solver counts output
/// intervals, and five times 8 us rounds to another number than an end time of 0.04 ms.
fn same_time_in(times: &[f64], time: f64) -> f64 {
    times
        .iter()
        .copied()
        .find(|other| is_same_authored_time(*other, time))
        .unwrap_or(time)
}

/// The step with each sampled time as the solver has it.
fn sampled_at_solved_times(step: &ProcedureStep, times_s: &[f64]) -> ProcedureStep {
    let mut step = step.clone();
    for request in &mut step.observations {
        let ObservationRequest::History(spec) = request else {
            continue;
        };
        if let SamplingPolicy::TimeSeconds(samples) = &mut spec.sampling {
            for sample in samples {
                *sample = same_time_in(times_s, *sample);
            }
        }
    }
    step
}

fn history_observations(
    step: &ProcedureStep,
    projection: &AnalysisProjection,
    series: &[ImpactFieldSeries],
    times_s: &[f64],
) -> Result<crate::pipeline::observation_history::EvaluatedObservationHistories, FeaRunError> {
    let coordinates: Vec<RecoveredFieldSample> = times_s
        .iter()
        .copied()
        .map(RecoveredFieldSample::TimeSeconds)
        .collect();
    let sources: Vec<HistoryFieldSeries<'_>> = published_fields()
        .iter()
        .zip(series)
        .map(|(field, values)| HistoryFieldSeries {
            quantity: field.quantity,
            source_field_id: field.field_id,
            location: field.location(),
            entity_domain: if field.nodal {
                RecoveredFieldEntityDomain::Nodes
            } else {
                RecoveredFieldEntityDomain::VolumeElements
            },
            value_shape: field.quantity.canonical_value_shape(),
            numeric_representation: RecoveredFieldNumericRepresentation::Real,
            snapshots: &values.snapshots,
        })
        .collect();
    evaluate_field_histories(
        &sampled_at_solved_times(step, times_s),
        HistoryTopology::Solid(projection),
        &coordinates,
        None,
        &sources,
    )
    .map_err(observation_error)
}

/// Outputs at the end time.
fn final_observations(
    step: &ProcedureStep,
    projection: &AnalysisProjection,
    series: &[ImpactFieldSeries],
    times_s: &[f64],
) -> Result<Vec<ObservationResult>, FeaRunError> {
    let mut terminal = step.clone();
    terminal
        .observations
        .retain(|request| !matches!(request, ObservationRequest::History(_)));
    if terminal.observations.is_empty() {
        return Ok(Vec::new());
    }
    if terminal.observations.iter().any(|request| {
        request
            .spec()
            .is_none_or(|spec| spec.sampling != SamplingPolicy::Final)
    }) {
        return Err(FeaRunError::Observation(
            "an impact step gives fields at its end time and histories over its output times"
                .into(),
        ));
    }
    let end = *times_s.last().ok_or_else(|| {
        FeaRunError::Observation("the impact solve produced no output time".into())
    })?;
    let published = published_fields();
    let definitions = published
        .iter()
        .map(|field| field.definition())
        .collect::<Result<Vec<_>, _>>()
        .map_err(observation_error)?;
    let plan = resolve_observation_plan(
        &terminal,
        projection,
        &definitions,
        ObservationLimits::default(),
    )
    .map_err(observation_error)?;
    let fields = definitions
        .iter()
        .zip(series)
        .filter_map(|(definition, values)| {
            let last = values.snapshots.last()?.clone();
            Some(RecoveredField::new(
                definition.clone(),
                RecoveredFieldSample::TimeSeconds(end),
                last,
            ))
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(observation_error)?;
    let catalog = RecoveredFieldCatalog::new(projection, fields).map_err(observation_error)?;
    evaluate_observations(&plan, projection, &catalog).map_err(observation_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// End and samples in several units; most of the pairs do not divide exactly as numbers.
    #[test]
    fn every_written_time_finds_the_time_the_solver_has() {
        for (end_ms, interval_count, sampled_us) in [
            (0.04, 5, [8.0, 24.0, 40.0]),
            (0.03, 3, [10.0, 20.0, 30.0]),
            (0.07, 7, [30.0, 60.0, 70.0]),
            (1.0, 10, [300.0, 700.0, 1000.0]),
        ] {
            let end = end_ms * 1.0e-3;
            let interval = end / interval_count as f64;
            let mut solved: Vec<f64> = (0..=interval_count)
                .map(|output| interval * output as f64)
                .collect();
            let last = solved.last_mut().unwrap();
            *last = same_time_in(&[end], *last);
            assert_eq!(*last, end);
            for sample in sampled_us {
                let read = same_time_in(&solved, sample * 1.0e-6);
                assert!(solved.contains(&read), "{sample} us of {end_ms} ms");
            }
        }
        // These differ, so the pairs above test something.
        assert_ne!(0.04 * 1.0e-3 / 5.0 * 5.0, 0.04 * 1.0e-3);
        assert_ne!(0.03 * 1.0e-3 / 3.0 * 3.0, 0.03 * 1.0e-3);
        assert_ne!(40.0 * 1.0e-6, 0.04 * 1.0e-3);
    }

    #[test]
    fn another_time_keeps_its_digits() {
        let solved = [0.0, 1.6e-5, 4.0e-5];
        for time in [8.0e-6, 1.6e-5 + 1.0e-12, 4.0e-5 - 1.0e-12] {
            assert_eq!(same_time_in(&solved, time), time);
        }
    }
}
