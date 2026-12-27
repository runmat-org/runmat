//! Assess checked acceptance rules against immutable, bounded result metadata.
//! This owner does not execute solvers or reinterpret observation reductions.
use super::{storage, AnalysisStudyRunData};
use runmat_analysis_core::{
    evaluate_assessment, lower_authored_observations, AssessmentMeasurement, AssessmentResult,
    AssessmentStatus, AuthoredAssessment,
};
use runmat_analysis_fea::{
    results::assessment::ScalarObservationEvidence, study::CompiledAnalysisStudy,
};
use runmat_execution::Digest;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedStudyAssessment {
    pub definition: AuthoredAssessment,
    pub result: AssessmentResult,
    pub study_definition: Digest,
    pub run_id: Option<String>,
    pub evidence: Option<ScalarObservationEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function_execution_identity: Option<Digest>,
    /// Bounded execution/return-contract diagnostic, separate from the engineering verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function_execution_diagnostic: Option<String>,
    /// The result against its limit as legends, reports and the Desktop print it: "Peak 76.3 MPa
    /// (element) · limit 184 MPa · factor 2.41". Written at publication in the unit and
    /// precision of the study's display of the assessed field; `None` for a function rule.
    /// Presentation only: no identity or receipt digest reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_line: Option<String>,
    /// Set when the assessed result is a peak stress the mesh has not settled; the result, its
    /// factor and the verdict then depend on the mesh. `summary_line` says so too. `None` makes
    /// no claim: the peak passed the check, or the check does not apply to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsettled_peak: Option<UnsettledPeak>,
    /// The output holds only the last value of the run, which can break the limit but not show
    /// that it held: what it says about the limit and the way to cover the run, in words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_value_only: Option<String>,
    /// Set when the verdict covers every computed time of the run and not only the output's own
    /// value at the end. `result` and `evidence` then hold the value that decided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub judged_samples: Option<JudgedSamples>,
    /// The run's movement warnings: a part moves as one block on soft supports
    /// (`FEA_STRUCTURAL_BLOCK_MOTION`), or the movement is too large for a linear study
    /// (`FEA_STRUCTURAL_LARGE_MOVEMENT`). They concern every result of the run, and `summary_line`
    /// marks them. The result, its factor and the verdict do not change.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub movement_warnings: Vec<MovementWarning>,
    /// Why the assessment gives no verdict although its output has a value: the value belongs to
    /// one side of a joint with a thermal resistance and cannot vouch for the other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict_withheld: Option<String>,
}

impl PublishedStudyAssessment {
    /// The value the assessment reads, in canonical SI units. `result.measured` states it with
    /// its dimension and is absent for a norm over a volume, which no unit measures.
    pub fn assessed_value(&self) -> Option<f64> {
        self.evidence.as_ref().map(|evidence| evidence.value)
    }
}

/// Sweep case attribution is retained outside the immutable per-study report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedCaseAssessments {
    pub case_id: String,
    pub assessments: Vec<PublishedStudyAssessment>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedStudyReassessment {
    pub study_definition: Digest,
    pub assessments: Vec<PublishedStudyAssessment>,
    pub evidence_artifact_path: String,
    /// The saved study's warnings on where an output was read: a point on the border of parts
    /// (`FEA_POINT_ON_PART_BORDER`) and a thermal output on a joint (`FEA_THERMAL_JOINT_SIDE`).
    /// They come from the saved run and are not part of the saved reassessment. Movement
    /// warnings are in `assessments`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<ReassessmentDiagnostic>,
}

/// One statement of the saved study that a reassessment repeats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReassessmentDiagnostic {
    pub code: String,
    pub message: String,
}

/// Host request anchored to both the current checked source and the original publication.
/// Criteria and callable definitions are resolved from checked source, never supplied by the UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeaReassessmentRequest {
    pub source_path: String,
    pub study_id: String,
    pub checked_revision: super::SourceDigest,
    pub original_definition: Digest,
    pub result_manifest_path: String,
}

pub(in crate::analysis) mod movement;
pub use movement::MovementWarning;
pub(crate) mod summary_line;
mod judged_samples;
mod last_value;
pub use judged_samples::{moment as judged_moment, JudgedSamples};
mod joint_point;
mod unsettled_peak;
pub use unsettled_peak::UnsettledPeak;
mod reassessment;
pub use reassessment::{
    prepare_saved_study_reassessment, prepare_saved_study_reassessment_for_source,
    reassess_saved_study, PreparedStudyReassessment,
};
#[cfg(test)]
use reassessment::{publish_study_reassessment, validate_reassessment_outputs};

/// Counts one evaluation accepts. The bytes it may read are not a setting: they follow the memory
/// this process may use, as saving a study's results does.
#[derive(Debug, Clone, Copy)]
pub struct AssessmentEvaluationLimits {
    pub maximum_assessments: usize,
    pub maximum_runs: usize,
}

impl Default for AssessmentEvaluationLimits {
    fn default() -> Self {
        Self {
            maximum_assessments: 4096,
            maximum_runs: 4096,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AssessmentEvaluationError {
    #[error("assessment study identity is invalid: {0}")]
    InvalidStudy(String),
    #[error("assessment criteria are invalid: {0}")]
    InvalidCriteria(String),
    #[error("{}", storage::record_format::refusal("assessment evidence is invalid", .0))]
    InvalidEvidence(String),
    #[error("assessment evaluation was cancelled")]
    Cancelled,
    #[error("the study has {count} assessments; one evaluation accepts {maximum}")]
    TooManyAssessments { count: usize, maximum: usize },
    #[error("the assessments read more than {maximum} runs, the most one evaluation accepts")]
    TooManyRuns { maximum: usize },
    #[error(transparent)]
    SavedFileTooLarge(#[from] storage::SavedFileTooLarge),
    #[error("evaluating the assessments needs more memory than RunMat may use for them")]
    ResourceLimit,
}

impl AssessmentEvaluationError {
    /// Whether the evaluation stopped at a capacity limit, not at invalid criteria or evidence.
    pub(in crate::analysis) fn is_capacity(&self) -> bool {
        matches!(
            self,
            Self::TooManyAssessments { .. }
                | Self::TooManyRuns { .. }
                | Self::SavedFileTooLarge(_)
                | Self::ResourceLimit
        )
    }
}

impl From<storage::AssessmentStoreError> for AssessmentEvaluationError {
    fn from(error: storage::AssessmentStoreError) -> Self {
        match error {
            storage::AssessmentStoreError::ResourceLimit => Self::ResourceLimit,
            storage::AssessmentStoreError::SavedFileTooLarge(file) => Self::SavedFileTooLarge(file),
            storage::AssessmentStoreError::Invalid(message) => Self::InvalidEvidence(message),
        }
    }
}

/// Evaluate only the authored outputs belonging to this checked study and publication.
/// Missing evidence remains indeterminate; storage corruption is a publication error.
pub fn assess_study_results(
    compiled: &CompiledAnalysisStudy,
    published: &AnalysisStudyRunData,
) -> Result<Vec<PublishedStudyAssessment>, String> {
    reassess_study_results(compiled, published, &compiled.assessments)
}

/// Evaluate revised criteria over existing outputs without executing or changing the study.
/// `compiled` is the original checked definition that produced `published`, not a replacement
/// definition with its revision fence removed. Each report retains the revised criterion and
/// the original study and numerical evidence identities.
pub fn reassess_study_results(
    compiled: &CompiledAnalysisStudy,
    published: &AnalysisStudyRunData,
    assessments: &[AuthoredAssessment],
) -> Result<Vec<PublishedStudyAssessment>, String> {
    reassess_study_results_with_limits(
        compiled,
        published,
        assessments,
        AssessmentEvaluationLimits::default(),
        || false,
    )
    .map_err(|e| e.to_string())
}

/// Bounded evaluation limits the criteria and metadata reads. Cancellation
/// aborts the operation; a partial prefix is never published as a complete assessment set.
pub fn reassess_study_results_with_limits(
    compiled: &CompiledAnalysisStudy,
    published: &AnalysisStudyRunData,
    assessments: &[AuthoredAssessment],
    limits: AssessmentEvaluationLimits,
    is_cancelled: impl Fn() -> bool,
) -> Result<Vec<PublishedStudyAssessment>, AssessmentEvaluationError> {
    let source =
        storage::capture_artifact_store().map_err(AssessmentEvaluationError::InvalidEvidence)?;
    evaluate_with_source(
        compiled,
        published,
        assessments,
        limits,
        is_cancelled,
        source.as_ref(),
    )
}

mod workspace;

pub(in crate::analysis) trait ScalarEvidenceSource {
    /// Prepared publication supplies a captured cumulative host allowance. Standalone
    /// reassessment reads each saved file within the memory this process may use.
    fn workspace_limit(&self) -> Result<Option<u64>, storage::AssessmentStoreError> {
        Ok(None)
    }

    fn load_scalar_evidence(
        &self,
        run_id: &str,
        maximum_bytes: u64,
        retained_workspace_bytes: u64,
    ) -> Result<Option<storage::AssessmentRunEvidence>, storage::AssessmentStoreError>;

    /// The run's per-mode scalar field of `quantity`, read for an assessment on a per-mode output.
    fn load_mode_values(
        &self,
        run_id: &str,
        quantity: runmat_analysis_core::ObservationQuantity,
        maximum_values: usize,
    ) -> Result<Option<storage::ModeValues>, storage::AssessmentStoreError>;

    /// Every number of the run's saved field `field_id`; `None` when the run saves no such field.
    fn load_field_values(
        &self,
        run_id: &str,
        field_id: &str,
    ) -> Result<Option<Vec<f64>>, storage::AssessmentStoreError>;
}
impl<T: storage::AnalysisArtifactStore + ?Sized> ScalarEvidenceSource for T {
    fn load_scalar_evidence(
        &self,
        run_id: &str,
        maximum_bytes: u64,
        _retained_workspace_bytes: u64,
    ) -> Result<Option<storage::AssessmentRunEvidence>, storage::AssessmentStoreError> {
        self.load_assessment_metadata(run_id, maximum_bytes)
    }
    fn load_mode_values(
        &self,
        run_id: &str,
        quantity: runmat_analysis_core::ObservationQuantity,
        maximum_values: usize,
    ) -> Result<Option<storage::ModeValues>, storage::AssessmentStoreError> {
        storage::load_mode_values(self, run_id, quantity, maximum_values)
    }
    fn load_field_values(
        &self,
        run_id: &str,
        field_id: &str,
    ) -> Result<Option<Vec<f64>>, storage::AssessmentStoreError> {
        let load = |selection: &_, options| {
            storage::AnalysisArtifactStore::load_field_values(self, run_id, selection, options)
        };
        storage::whole_field(load, field_id).map_err(storage::AssessmentStoreError::Invalid)
    }
}
impl ScalarEvidenceSource for storage::AnalysisPublicationBuilder {
    fn workspace_limit(&self) -> Result<Option<u64>, storage::AssessmentStoreError> {
        self.assessment_workspace_limit()
            .map(Some)
            .map_err(Into::into)
    }
    fn load_scalar_evidence(
        &self,
        run_id: &str,
        maximum_bytes: u64,
        retained_workspace_bytes: u64,
    ) -> Result<Option<storage::AssessmentRunEvidence>, storage::AssessmentStoreError> {
        self.load_assessment_metadata_admitted(run_id, maximum_bytes, retained_workspace_bytes)
    }
    fn load_mode_values(
        &self,
        run_id: &str,
        quantity: runmat_analysis_core::ObservationQuantity,
        maximum_values: usize,
    ) -> Result<Option<storage::ModeValues>, storage::AssessmentStoreError> {
        storage::AnalysisPublicationBuilder::load_mode_values(
            self,
            run_id,
            quantity,
            maximum_values,
        )
    }
    fn load_field_values(
        &self,
        run_id: &str,
        field_id: &str,
    ) -> Result<Option<Vec<f64>>, storage::AssessmentStoreError> {
        storage::AnalysisPublicationBuilder::load_field_values(self, run_id, field_id)
    }
}

pub(in crate::analysis) fn evaluate_with_source(
    compiled: &CompiledAnalysisStudy,
    published: &AnalysisStudyRunData,
    assessments: &[AuthoredAssessment],
    limits: AssessmentEvaluationLimits,
    is_cancelled: impl Fn() -> bool,
    source: &(impl ScalarEvidenceSource + ?Sized),
) -> Result<Vec<PublishedStudyAssessment>, AssessmentEvaluationError> {
    use AssessmentEvaluationError as Error;
    if is_cancelled() {
        return Err(Error::Cancelled);
    }
    if assessments.len() > limits.maximum_assessments {
        return Err(Error::TooManyAssessments {
            count: assessments.len(),
            maximum: limits.maximum_assessments,
        });
    }
    let study_definition = compiled
        .definition_digest()
        .map_err(|e| Error::InvalidStudy(e.to_string()))?;
    if published.study_fingerprint != study_definition.to_string() {
        return Err(Error::InvalidStudy(
            "evidence belongs to another checked study revision".into(),
        ));
    }
    if compiled.study_id != published.study_id || compiled.model.model_id.0 != published.model_id {
        return Err(Error::InvalidStudy(
            "publication belongs to another study".into(),
        ));
    }
    let workspace = workspace::Workspace::capture(source)?;
    workspace.admit(&(&compiled.outputs, assessments))?;
    let output_types = runmat_analysis_core::authored_output_types(
        &compiled.outputs,
        &compiled.model.sequence.steps,
    )
    .map_err(|e| Error::InvalidStudy(e.to_string()))?;
    runmat_analysis_core::validate_assessments(assessments, &output_types)
        .map_err(Error::InvalidCriteria)?;
    if assessments.is_empty() {
        return Ok(Vec::new());
    }
    let observations =
        lower_authored_observations(&compiled.outputs, &compiled.model.sequence.steps)
            .map_err(|e| Error::InvalidStudy(e.to_string()))?;
    let mut reports = Vec::new();
    let mut metadata_by_run = std::collections::BTreeMap::new();
    let mut judged_by_run = std::collections::BTreeMap::new();
    for definition in assessments {
        if is_cancelled() {
            return Err(Error::Cancelled);
        }
        let producer = observations
            .iter()
            .find(|o| o.request.observation_id().0 == definition.output_id)
            .ok_or_else(|| {
                Error::InvalidCriteria("checked output has no observation producer".into())
            })?;
        let step = published
            .steps
            .iter()
            .find(|s| s.procedure_step.step_id == producer.step_id);
        let mut evidence = None;
        let mut measurement = None;
        let mut per_mode_result = None;
        let mut over_run = None;
        let mut unreadable = None;
        let last_value = step.and_then(|step| last_value::of(producer, &step.procedure_step));
        if let Some(step) = step {
            if !metadata_by_run.contains_key(step.run_id.as_str())
                && metadata_by_run.len() >= limits.maximum_runs
            {
                return Err(Error::TooManyRuns {
                    maximum: limits.maximum_runs,
                });
            }
            let retained_workspace =
                workspace.admit(&(&output_types, &observations, &metadata_by_run, &reports))?;
            if !metadata_by_run.contains_key(step.run_id.as_str()) {
                // The original store authenticates this projection; cumulative admission
                // occurs before its copy and before joining the existing cache.
                let loaded = source.load_scalar_evidence(
                    &step.run_id,
                    workspace.run_artifact_bytes()?,
                    retained_workspace,
                )?;
                metadata_by_run.insert(step.run_id.as_str(), loaded);
            }
            let metadata = &metadata_by_run[step.run_id.as_str()];
            if let Some(metadata) = metadata.as_ref() {
                if metadata.identity != step.identity {
                    return Err(Error::InvalidEvidence(
                        "evidence belongs to another numerical run".into(),
                    ));
                }
                if runmat_analysis_core::assessment_output_is_per_mode(
                    output_types.get(&definition.output_id),
                ) {
                    let assessed = assess_per_mode(
                        source,
                        definition,
                        producer,
                        output_types.get(&definition.output_id),
                        step,
                        metadata,
                    )?;
                    if let Some((result, candidate)) = assessed {
                        per_mode_result = Some(result);
                        workspace.admit(&(
                            &output_types,
                            &observations,
                            &reports,
                            &metadata_by_run,
                            &candidate,
                        ))?;
                        evidence = Some(candidate);
                    }
                }
                let mut candidates = metadata
                    .observation_scalars
                    .iter()
                    .filter(|e| e.observation_id.0 == definition.output_id);
                if let Some(candidate) = candidates.next() {
                    if candidates.next().is_some() {
                        return Err(Error::InvalidEvidence(
                            "output has ambiguous scalar evidence".into(),
                        ));
                    }
                    if !candidate.value.is_finite() {
                        return Err(Error::InvalidEvidence(
                            "an assessed value is not finite".into(),
                        ));
                    }
                    measurement = Some(AssessmentMeasurement {
                        value: candidate.value,
                        // No dimension for a norm over a volume, which only a function assesses.
                        dimension: runmat_analysis_core::assessment_output_descriptor(
                            output_types.get(&definition.output_id),
                        ),
                        complete: true,
                        numerically_acceptable: step.numerically_acceptable
                            && metadata.numerically_acceptable,
                        absolute_error_bound: None,
                    });
                    // Reserve the upcoming evidence copy while the authenticated cache lives.
                    workspace.admit(&(
                        &output_types,
                        &observations,
                        &reports,
                        &metadata_by_run,
                        candidate,
                    ))?;
                    evidence = Some(candidate.clone());
                }
                if last_value.is_some() && judged_samples::applies(definition) {
                    if !judged_by_run.contains_key(step.run_id.as_str()) {
                        // Every such limit on this run, so that each saved field is read once.
                        let producers = observations
                            .iter()
                            .filter(|output| {
                                output.step_id == producer.step_id
                                    && last_value::of(output, &step.procedure_step).is_some()
                                    && assessments.iter().any(|assessment| {
                                        assessment.output_id == output.request.observation_id().0
                                            && judged_samples::applies(assessment)
                                    })
                            })
                            .collect::<Vec<_>>();
                        let judged = judged_samples::evaluate(
                            compiled,
                            published,
                            step,
                            &producers,
                            metadata,
                            source,
                            &workspace,
                            retained_workspace,
                            &is_cancelled,
                        )?;
                        judged_by_run.insert(step.run_id.as_str(), judged);
                    }
                    match judged_by_run[step.run_id.as_str()].get(&definition.output_id) {
                        Some(judged_samples::Judged::Extremes(extremes)) => {
                            let dimension = runmat_analysis_core::assessment_output_descriptor(
                                output_types.get(&definition.output_id),
                            )
                            .ok_or_else(|| {
                                Error::InvalidCriteria(
                                    "output has no scalar physical dimension".into(),
                                )
                            })?;
                            over_run = extremes.assess(
                                definition,
                                dimension,
                                step.numerically_acceptable && metadata.numerically_acceptable,
                            )?;
                        }
                        Some(judged_samples::Judged::Unreadable(reason)) => {
                            unreadable = Some(reason.as_str());
                        }
                        Some(judged_samples::Judged::NotSaved) | None => {}
                    }
                }
            }
        }
        let movement_warnings = step
            .and_then(|step| metadata_by_run.get(step.run_id.as_str())?.as_ref())
            .map(|metadata| &metadata.movement_warnings);
        // Definition plus result identifiers may both be copied into the report. Use the
        // shared structural profile before growth; existing reports/cache remain charged.
        workspace.admit(&(
            &output_types,
            &observations,
            &metadata_by_run,
            &reports,
            definition,
            definition,
            &evidence,
            step.map(|step| &step.run_id),
            movement_warnings,
        ))?;
        let mut judged_samples = None;
        let mut last_value_only = None;
        let result = match (per_mode_result, over_run, last_value) {
            (Some(result), ..) => result,
            (None, Some((result, decided, judged)), _) => {
                evidence = Some(decided);
                judged_samples = Some(judged);
                result
            }
            (None, None, Some(last)) => {
                let result = last_value::evaluate(definition, measurement);
                let broken = result.status == AssessmentStatus::Failed;
                last_value_only = Some(last_value::sentence(definition, last, broken, unreadable));
                result
            }
            (None, None, None) => evaluate_assessment(definition, measurement),
        };
        let mut report = PublishedStudyAssessment {
            definition: definition.clone(),
            result,
            study_definition,
            run_id: step.map(|s| s.run_id.clone()),
            evidence,
            function_execution_identity: None,
            function_execution_diagnostic: None,
            summary_line: None,
            unsettled_peak: None,
            last_value_only,
            judged_samples,
            movement_warnings: movement_warnings.cloned().unwrap_or_default(),
            verdict_withheld: None,
        };
        joint_point::withhold(&mut report);
        report.unsettled_peak = unsettled_peak::of(&report, producer);
        report.summary_line =
            summary_line::published_line(&report, producer, &observations, &compiled.displays);
        workspace.admit(&(
            &output_types,
            &observations,
            &metadata_by_run,
            &reports,
            &report,
        ))?;
        reports.push(report);
    }
    if is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(reports)
}

/// The most modes an assessment on a per-mode output reads: far above any admitted mode count.
const MAXIMUM_ASSESSED_MODES: usize = 1 << 20;

/// Assess a per-mode output: read the run's per-mode field of the output's quantity and hold
/// every mode to the bounds ([`runmat_analysis_core::evaluate_per_mode_assessment`]). The
/// evidence is the governing mode's value, with its 1-based mode number as the sample. `None`
/// when the run stores no such field, which leaves the assessment indeterminate (missing output).
fn assess_per_mode(
    source: &(impl ScalarEvidenceSource + ?Sized),
    definition: &AuthoredAssessment,
    producer: &runmat_analysis_core::LoweredAuthoredObservation,
    output: Option<&runmat_analysis_core::AuthoredOutputType>,
    step: &super::AnalysisStudyStepRunData,
    metadata: &storage::AssessmentRunEvidence,
) -> Result<Option<(AssessmentResult, ScalarObservationEvidence)>, AssessmentEvaluationError> {
    use AssessmentEvaluationError as Error;
    let quantity = producer
        .request
        .spec()
        .map(|spec| spec.quantity)
        .ok_or_else(|| Error::InvalidCriteria("per-mode output has no field quantity".into()))?;
    let dimension = runmat_analysis_core::assessment_output_descriptor(output)
        .ok_or_else(|| Error::InvalidCriteria("output has no scalar physical dimension".into()))?;
    let Some(modes) = source.load_mode_values(&step.run_id, quantity, MAXIMUM_ASSESSED_MODES)?
    else {
        return Ok(None);
    };
    let numerically_acceptable = step.numerically_acceptable && metadata.numerically_acceptable;
    let measurements = modes
        .values
        .iter()
        .map(|value| {
            // The store authenticates finite values, so a value that is not finite is corrupt.
            if !value.is_finite() {
                return Err(Error::InvalidEvidence("a mode value is not finite".into()));
            }
            Ok(AssessmentMeasurement {
                value: *value,
                dimension: Some(dimension),
                complete: true,
                numerically_acceptable,
                absolute_error_bound: None,
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let (result, governing) =
        runmat_analysis_core::evaluate_per_mode_assessment(definition, &measurements);
    let Some(governing) = governing else {
        return Ok(None);
    };
    let source_identity = serde_json::to_vec(&(&metadata.identity, &modes))
        .map(Digest::sha256)
        .map_err(|error| Error::InvalidEvidence(error.to_string()))?;
    Ok(Some((
        result,
        ScalarObservationEvidence {
            observation_id: runmat_analysis_core::ObservationId(definition.output_id.clone()),
            value: modes.values[governing],
            source_identity,
            sample: Some(
                runmat_analysis_fea::results::field::RecoveredFieldSample::ModeIndex(governing + 1),
            ),
            entity: None,
            source_field_id: Some(modes.field_id),
            recovery_difference: None,
            joint_point: None,
        },
    )))
}

#[cfg(test)]
pub(super) mod tests;
