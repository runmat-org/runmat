//! A limit on an output of a run through time judges the output at every time the run computed.
//!
//! The output itself keeps stating the value at the end. The verdict evaluates it again on the
//! fields the run saved, one time after the other, and holds the largest and the smallest value
//! to the limit.
use std::collections::BTreeMap;

use runmat_analysis_core::{
    AssessmentMeasurement, AssessmentQuantity, AssessmentResult, AssessmentRule,
    AuthoredAssessment, LoweredAuthoredObservation,
};
use runmat_analysis_fea::results::{
    assessment::{scalar_observation_evidence, ScalarObservationEvidence},
    field::RecoveredFieldSample,
    observation::{ObservationError, SavedSampleOutput, SavedSampleTopology},
};
use runmat_analysis_fea::study::CompiledAnalysisStudy;
use runmat_execution::Digest;
use runmat_types::physical::result_text::format_time;
use serde::{Deserialize, Serialize};

use super::{
    workspace::Workspace, AssessmentEvaluationError as Error, PublishedStudyAssessment,
    ScalarEvidenceSource,
};
use crate::analysis::{storage, AnalysisStudyRunData, AnalysisStudyStepRunData};

/// Whether the state at the start of the run is judged like every later one.
const START_COUNTS: bool = true;

/// The computed times an assessment judged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JudgedSamples {
    /// How many computed times were judged.
    pub count: u32,
    /// The value that decided is the one at the start of the run.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub at_start: bool,
    /// Which value decided and when it occurred, in words.
    pub message: String,
}

/// The computed time whose value decided `assessment`. `None` when it judged a single value.
pub fn moment(assessment: &PublishedStudyAssessment) -> Option<RecoveredFieldSample> {
    assessment.judged_samples.as_ref()?;
    assessment.evidence.as_ref()?.sample
}

/// An output's extreme values over the run; among equal values the first one.
#[derive(Debug, Clone, Serialize)]
pub(super) struct Extremes {
    count: u32,
    first_s: f64,
    last_s: f64,
    /// The time in seconds and the value there.
    largest: (f64, ScalarObservationEvidence),
    smallest: (f64, ScalarObservationEvidence),
}

#[derive(Debug, Clone, Serialize)]
pub(super) enum Judged {
    Extremes(Box<Extremes>),
    /// The run doesn't save what this output reads at every computed time.
    NotSaved,
    /// The saved times can't be read, for the reason given.
    Unreadable(String),
}

/// Whether the verdict on `definition` can come from a largest or a smallest value.
pub(super) fn applies(definition: &AuthoredAssessment) -> bool {
    !matches!(definition.rule, AssessmentRule::Function { .. })
}

struct Pending<'a> {
    output_id: &'a str,
    output: SavedSampleOutput,
    extremes: Option<Extremes>,
    /// Why the output can't be judged after all.
    refusal: Option<String>,
}

/// Evaluates each of `producers`, outputs of `step` at its end, at every time the run saved. Each
/// saved field is read once and only one is held at a time. What can't be read leaves the limit
/// without a verdict from the run, and never costs the solve its results.
pub(super) fn evaluate(
    compiled: &CompiledAnalysisStudy,
    published: &AnalysisStudyRunData,
    step: &AnalysisStudyStepRunData,
    producers: &[&LoweredAuthoredObservation],
    metadata: &storage::AssessmentRunEvidence,
    source: &(impl ScalarEvidenceSource + ?Sized),
    workspace: &Workspace,
    retained_bytes: u64,
    is_cancelled: &impl Fn() -> bool,
) -> Result<BTreeMap<String, Judged>, Error> {
    let all = |judged: Judged| {
        producers
            .iter()
            .map(|producer| (output_id(producer).to_owned(), judged.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    let times = &metadata.saved_times_s;
    let first = usize::from(!START_COUNTS);
    if times.len() <= first
        || times.iter().any(|time| !time.is_finite())
        || times.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Ok(all(Judged::NotSaved));
    }
    let mesh = match mesh(compiled, published) {
        Ok(mesh) => mesh,
        Err(reason) => return Ok(all(Judged::Unreadable(reason))),
    };
    let topology_bytes =
        runmat_analysis_fea::results::observation::solid_observation_topology_resident_bytes_for_mesh(
            &mesh,
        )
        ;
    let topology_bytes = match topology_bytes {
        Ok(bytes) => bytes,
        Err(error) => return Ok(all(Judged::Unreadable(error.to_string()))),
    };
    let retained_bytes = retained_bytes.saturating_add(topology_bytes);
    const NO_MEMORY: &str =
        "the memory left for publishing the results can't hold the saved fields";
    if !workspace.holds(retained_bytes) {
        return Ok(all(Judged::Unreadable(NO_MEMORY.into())));
    }
    let topology = match SavedSampleTopology::derive(&compiled.model, &mesh) {
        Ok(topology) => topology,
        Err(error) => return Ok(all(Judged::Unreadable(error.to_string()))),
    };
    drop(mesh);
    let mut judged = BTreeMap::new();
    let mut fields: BTreeMap<String, Vec<Pending<'_>>> = BTreeMap::new();
    for producer in producers {
        let output_id = output_id(producer);
        // The step's own request names the mesh entities of its target; the authored one does not.
        let bound = step
            .procedure_step
            .observations
            .iter()
            .find(|request| request.observation_id().0 == output_id)
            .map(|request| {
                let output = SavedSampleOutput::resolve(&step.procedure_step, request, &topology)?;
                output
                    .map(|output| Ok((output.field_len(&topology)?, output)))
                    .transpose()
            })
            .transpose()
            .map(Option::flatten);
        let (values, output) = match bound {
            Ok(Some(bound)) => bound,
            Ok(None) => {
                judged.insert(output_id.to_owned(), Judged::NotSaved);
                continue;
            }
            Err(error) => {
                let error: ObservationError = error;
                judged.insert(output_id.to_owned(), Judged::Unreadable(error.to_string()));
                continue;
            }
        };
        // The numbers as stored and as decoded are held together while a field is read.
        let field_bytes = values.saturating_mul(2 * std::mem::size_of::<f64>()) as u64;
        if !workspace.holds(retained_bytes.saturating_add(field_bytes)) {
            judged.insert(output_id.to_owned(), Judged::Unreadable(NO_MEMORY.into()));
            continue;
        }
        fields.entry(output.field_id(0)).or_default().push(Pending {
            output_id,
            output,
            extremes: None,
            refusal: None,
        });
    }
    for pending in fields.into_values() {
        judged.extend(over_times(
            step,
            pending,
            times,
            first,
            metadata,
            &topology,
            source,
            is_cancelled,
        )?);
    }
    Ok(judged)
}

/// The extreme values of outputs that read the same saved field.
#[allow(clippy::too_many_arguments)]
fn over_times(
    step: &AnalysisStudyStepRunData,
    mut pending: Vec<Pending<'_>>,
    times: &[f64],
    first: usize,
    metadata: &storage::AssessmentRunEvidence,
    topology: &SavedSampleTopology,
    source: &(impl ScalarEvidenceSource + ?Sized),
    is_cancelled: &impl Fn() -> bool,
) -> Result<BTreeMap<String, Judged>, Error> {
    let all = |pending: &[Pending<'_>], judged: Judged| {
        pending
            .iter()
            .map(|pending| (pending.output_id.to_owned(), judged.clone()))
            .collect()
    };
    let mut at_end = vec![f64::NAN; pending.len()];
    for (index, time) in times.iter().copied().enumerate().skip(first) {
        if is_cancelled() {
            return Err(Error::Cancelled);
        }
        let field_id = pending[0].output.field_id(index);
        let values = match source.load_field_values(&step.run_id, &field_id) {
            Ok(Some(values)) => values,
            Ok(None) => return Ok(all(&pending, Judged::NotSaved)),
            Err(error) => {
                let reason = super::workspace::store_error(error).to_string();
                return Ok(all(&pending, Judged::Unreadable(reason)));
            }
        };
        let field = match pending[0].output.field(topology, values) {
            Ok(field) => field,
            Err(error) => return Ok(all(&pending, Judged::Unreadable(error.to_string()))),
        };
        for (pending, at_end) in pending.iter_mut().zip(&mut at_end) {
            let result = match pending.output.evaluate(topology, &field) {
                Ok(result) => result,
                Err(error) => {
                    pending.refusal.get_or_insert_with(|| error.to_string());
                    continue;
                }
            };
            let Some(mut evidence) = scalar_observation_evidence(&result) else {
                // No verdict can rest on the other times alone.
                pending.refusal.get_or_insert_with(|| {
                    format!("the output has no finite value at {}", format_time(time))
                });
                continue;
            };
            evidence.sample = Some(RecoveredFieldSample::TimeSeconds(time));
            evidence.source_field_id = Some(field_id.clone());
            *at_end = evidence.value;
            match &mut pending.extremes {
                None => pending.extremes = Some(Extremes::at(time, evidence)),
                Some(extremes) => extremes.include(time, evidence),
            }
        }
    }
    let mut judged = BTreeMap::new();
    for (pending, at_end) in pending.into_iter().zip(at_end) {
        let stated = metadata
            .observation_scalars
            .iter()
            .find(|evidence| evidence.observation_id.0 == pending.output_id)
            .map(|evidence| evidence.value);
        let outcome = match (pending.refusal, pending.extremes) {
            (Some(reason), _) => Judged::Unreadable(reason),
            // The saved fields must give the output's own value at the end, digit for digit.
            (None, Some(mut extremes)) if stated == Some(at_end) => {
                for (_, evidence) in [&mut extremes.largest, &mut extremes.smallest] {
                    evidence.source_identity = serde_json::to_vec(&(
                        &metadata.identity,
                        &evidence.source_identity,
                        &evidence.source_field_id,
                        &evidence.sample,
                    ))
                    .map(Digest::sha256)
                    .map_err(|error| Error::InvalidEvidence(error.to_string()))?;
                }
                Judged::Extremes(Box::new(extremes))
            }
            _ => Judged::Unreadable(
                "the saved fields don't give the output's value at the end".into(),
            ),
        };
        judged.insert(pending.output_id.to_owned(), outcome);
    }
    Ok(judged)
}

fn output_id(producer: &LoweredAuthoredObservation) -> &str {
    &producer.request.observation_id().0
}

/// The mesh the study was solved on, or why it can't be used.
fn mesh(
    compiled: &CompiledAnalysisStudy,
    published: &AnalysisStudyRunData,
) -> Result<runmat_meshing_core::SolverMeshArtifact, String> {
    let path = published
        .solver_mesh_artifact_path
        .as_deref()
        .ok_or("the results name no mesh to read them on")?;
    let mesh = crate::analysis::solver_mesh_artifact::load_solver_mesh_artifact(path.as_ref())
        .map_err(|error| format!("the study's mesh can't be read ({error})"))?;
    if mesh.canonical_digest != compiled.solver_mesh_digest {
        return Err("the saved mesh isn't the one the study was solved on".into());
    }
    Ok(mesh)
}

impl Extremes {
    fn at(time: f64, evidence: ScalarObservationEvidence) -> Self {
        Self {
            count: 1,
            first_s: time,
            last_s: time,
            largest: (time, evidence.clone()),
            smallest: (time, evidence),
        }
    }

    /// Adds the value at a later time. An equal value leaves the earlier one in place.
    fn include(&mut self, time: f64, evidence: ScalarObservationEvidence) {
        self.count += 1;
        self.last_s = time;
        if evidence.value > self.largest.1.value {
            self.largest = (time, evidence);
        } else if evidence.value < self.smallest.1.value {
            self.smallest = (time, evidence);
        }
    }

    /// The verdict: a maximum holds the largest value, a minimum the smallest, a range both. For
    /// a range the value that breaks it furthest decides, else the one closest to its bound.
    pub(super) fn assess(
        &self,
        definition: &AuthoredAssessment,
        dimension: runmat_types::physical::DynamicDimension,
        numerically_acceptable: bool,
    ) -> Result<Option<(AssessmentResult, ScalarObservationEvidence, JudgedSamples)>, Error> {
        let (minimum, maximum) = definition.rule.bounds();
        let mut candidates = Vec::with_capacity(2);
        candidates.extend(maximum.map(|_| (&self.largest, "largest")));
        candidates.extend(minimum.map(|_| (&self.smallest, "smallest")));
        let measurements = candidates
            .iter()
            .map(|((_, evidence), _)| {
                Ok(AssessmentMeasurement {
                    quantity: AssessmentQuantity::try_from_descriptor(dimension, evidence.value)
                        .map_err(|error| {
                            Error::InvalidEvidence(format!("invalid assessment quantity: {error}"))
                        })?,
                    complete: true,
                    numerically_acceptable,
                    absolute_error_bound: None,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let (result, governing) =
            runmat_analysis_core::evaluate_per_mode_assessment(definition, &measurements);
        Ok(governing.map(|governing| {
            let ((time, evidence), which) = candidates[governing];
            let judged = self.judged(&definition.output_id, *time, which);
            (result, evidence.clone(), judged)
        }))
    }

    fn judged(&self, output: &str, time: f64, which: &str) -> JudgedSamples {
        let count = self.count;
        let at_start = START_COUNTS && count > 1 && time == self.first_s;
        let shown = format_time(time);
        let message = if at_start {
            format!(
                "Judged at all {count} computed times; the {which} value is at the start, \
                 {shown}. To judge only the end, put the limit on a sample there, `output at_end \
                 = sample(output.{output}, over = time, at = [{}])`.",
                format_time(self.last_s).replace('µ', "u")
            )
        } else {
            format!("Judged at all {count} computed times; the {which} value is at {shown}.")
        };
        JudgedSamples {
            count,
            at_start,
            message,
        }
    }
}

#[cfg(test)]
mod tests;
