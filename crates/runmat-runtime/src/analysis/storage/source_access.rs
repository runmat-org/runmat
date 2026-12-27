//! Original results and authenticated metadata through the configured store owner.
//! Each read resolves the attempt and loads its records from one snapshot of the store.
use super::*;

fn reads<T>(operation: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    with_result_reads(operation).map_err(|error| error.to_string())?
}

pub fn load_run_result(run_id: &str) -> Result<Option<AnalysisRunResult>, String> {
    reads(|| {
        let guard = capture_artifact_store()?;
        guard.load_run(&guard.resolve_run_attempt(run_id)?)
    })
}

pub fn load_structural_frequency_result(
    run_id: &str,
) -> Result<Option<AnalysisStudyStepRunData>, String> {
    reads(|| {
        let guard = capture_artifact_store()?;
        guard.load_structural_frequency(&guard.resolve_run_attempt(run_id)?)
    })
}

pub fn load_acoustic_frequency_result(
    run_id: &str,
) -> Result<Option<AnalysisStudyStepRunData>, String> {
    reads(|| {
        let guard = capture_artifact_store()?;
        guard.load_acoustic_frequency(&guard.resolve_run_attempt(run_id)?)
    })
}

pub fn load_run_metadata(run_id: &str) -> Result<Option<AnalysisRunResult>, String> {
    reads(|| {
        let guard = capture_artifact_store()?;
        guard.load_run_metadata(&guard.resolve_run_attempt(run_id)?)
    })
}

pub fn load_assessment_metadata(
    run_id: &str,
    maximum_bytes: u64,
) -> Result<Option<AssessmentRunEvidence>, AssessmentStoreError> {
    with_result_reads(|| {
        let guard = capture_artifact_store().map_err(AssessmentStoreError::Invalid)?;
        let run_id = guard
            .resolve_run_attempt(run_id)
            .map_err(AssessmentStoreError::Invalid)?;
        guard.load_assessment_metadata(&run_id, maximum_bytes)
    })
    .map_err(|error| AssessmentStoreError::Invalid(error.to_string()))?
}

/// Gives the output fields of a stored run their units, which the run's record alone does not
/// determine. The saved study is read only when `descriptors` has a field without a unit.
pub(crate) fn state_output_units<'a>(
    run_id: &str,
    descriptors: impl IntoIterator<Item = &'a mut super::super::AnalysisFieldDescriptor>,
) -> Result<(), String> {
    let mut unstated = descriptors
        .into_iter()
        .filter(|descriptor| descriptor.unit.is_none())
        .peekable();
    if unstated.peek().is_none() {
        return Ok(());
    }
    let outputs = reads(|| {
        let guard = capture_artifact_store()?;
        guard.load_run_outputs(&guard.resolve_run_attempt(run_id)?)
    })?;
    if let Some(outputs) = outputs {
        for descriptor in unstated {
            descriptor.unit = outputs.unit(&descriptor.field_id);
        }
    }
    Ok(())
}

/// Which RunMat saved a stored result; `None` when no result has this run id.
pub(in crate::analysis) fn record_origin(run_id: &str) -> Result<Option<ResultOrigin>, String> {
    saved_record_origin(run_id).map_err(|error| match error {
        AssessmentStoreError::Invalid(message) => message,
        limited => limited.to_string(),
    })
}

/// The content digest of a stored result's record; `None` when no result has this run id.
pub(in crate::analysis) fn record_digest(run_id: &str) -> Result<Option<Digest>, String> {
    reads(|| capture_artifact_store()?.record_digest(run_id))
}

/// As [`record_origin`], with a record too large to open kept apart from a damaged one.
pub(in crate::analysis) fn saved_record_origin(
    run_id: &str,
) -> Result<Option<ResultOrigin>, AssessmentStoreError> {
    with_result_reads(|| {
        let guard = capture_artifact_store().map_err(AssessmentStoreError::Invalid)?;
        let run_id = guard
            .resolve_run_attempt(run_id)
            .map_err(AssessmentStoreError::Invalid)?;
        guard.record_origin(&run_id)
    })
    .map_err(|error| AssessmentStoreError::Invalid(error.to_string()))?
}

/// Which other RunMat version saved a stored result, for a label beside its picture.
///
/// `None` means that this version saved the result. `Some` names the version that did;
/// [`ResultOrigin::view_only`] says whether the result can only be viewed, plotted and exported.
///
/// A run id without a stored result is an error, and so is a result whose record is damaged or
/// has a format this version does not open. The error is the sentence that opening the result
/// gives.
///
/// This reads and checks the result's run record: its metadata and field list, without field
/// values. Where result storage is reached only through a transaction, such as in the browser,
/// call it inside [`with_artifact_access`], as for the other result reads.
pub fn result_origin(run_id: &str) -> Result<Option<ResultOrigin>, String> {
    let origin =
        record_origin(run_id)?.ok_or_else(|| format!("no stored result has run id `{run_id}`"))?;
    let written_here = record_format::writer_version().as_ref() == Some(&origin.runmat_version);
    Ok((origin.view_only || !written_here).then_some(origin))
}

/// The format of a stored result that this version cannot open, for the details of its refusal.
pub(in crate::analysis) fn unreadable_record_format(run_id: &str) -> Option<String> {
    let listed = reads(|| {
        let guard = capture_artifact_store()?;
        let run_id = guard.resolve_run_attempt(run_id)?;
        // Listing decodes every stored result, so a result that opens is answered without it.
        if matches!(guard.record_origin(&run_id), Ok(Some(_))) {
            return Ok(None);
        }
        Ok(guard
            .list_stored_runs()?
            .unreadable
            .into_iter()
            .find(|result| result.run_id == run_id))
    });
    // The refusal itself is already the answer; a list that fails adds nothing to it.
    listed.ok().flatten().map(|result| result.record_format)
}

/// Committed attempts of a definition run id, oldest first; the last is what the definition
/// run id resolves to.
pub fn run_attempts(definition_run_id: &str) -> Result<Vec<String>, String> {
    reads(|| capture_artifact_store()?.run_attempts(definition_run_id))
}

/// A definition run id resolves to its latest committed attempt; any other id is itself.
pub fn resolve_run_attempt(run_id: &str) -> Result<String, String> {
    reads(|| capture_artifact_store()?.resolve_run_attempt(run_id))
}
