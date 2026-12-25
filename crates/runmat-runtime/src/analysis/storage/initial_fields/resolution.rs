use super::*;
use runmat_analysis_core::{AnalysisModel, ProcedureStep};

pub fn export_initial_field(
    run_id: &str,
    field_id: &str,
    maximum: u64,
) -> Result<Option<InitialFieldBinding>, AnalysisPublicationError> {
    capture_artifact_store()
        .map_err(AnalysisPublicationError::from)?
        .export_initial_field(run_id, field_id, maximum)
}

pub fn resolve_initial_fields(
    model: &AnalysisModel,
    step: &ProcedureStep,
    maximum: u64,
) -> Result<Vec<InitialFieldBinding>, AnalysisPublicationError> {
    let references = model
        .initial_conditions
        .iter()
        .filter(|condition| condition.applies_to_step(step))
        .filter_map(|condition| condition.field_artifact_ref());
    resolve_initial_field_references(references, maximum)
}

/// Resolve a closed source union with one cumulative read/residency allowance.
pub fn resolve_initial_field_references<'a>(
    references: impl Iterator<Item = &'a runmat_analysis_core::InitialFieldArtifactRef>,
    maximum: u64,
) -> Result<Vec<InitialFieldBinding>, AnalysisPublicationError> {
    let mut references = references.peekable();
    if references.peek().is_none() {
        return Ok(Vec::new());
    }
    let store = capture_artifact_store().map_err(AnalysisPublicationError::from)?;
    let mut result: Vec<InitialFieldBinding> = Vec::new();
    let mut remaining = maximum;
    for reference in references {
        if result.iter().any(|field| field.reference() == reference) {
            continue;
        }
        let Some(binding) =
            store.export_initial_field(&reference.artifact_id, &reference.field_id, remaining)?
        else {
            let Some(fields) = store.initial_field_ids(&reference.artifact_id, remaining)? else {
                let saved = store.newest_startable_runs(LISTED_RUNS, remaining).ok();
                return Err(missing_run(&reference.artifact_id, saved).into());
            };
            return Err(missing_field(reference, fields).into());
        };
        if binding.reference() != reference {
            let right = binding.reference();
            return Err(format!(
                "The saved field `{}` of run `{}` doesn't match the checksums in the study. The right ones are: content_digest = \"{}\", topology_digest = \"{}\". If this is the result you want to start from, copy them into `field_artifact`.",
                right.field_id, right.artifact_id, right.content_digest, right.topology_digest
            )
            .into());
        }
        let charge = publication::resident(&binding, remaining)?
            .checked_mul(3)
            .ok_or_else(|| AnalysisPublicationError::ResourceLimit {
                message: "initial source residency overflow".into(),
            })?;
        remaining = remaining.checked_sub(charge).ok_or_else(|| {
            AnalysisPublicationError::ResourceLimit {
                message: "initial sources exceed cumulative read allowance".into(),
            }
        })?;
        result.push(binding);
    }
    Ok(result)
}

/// Saved runs named when a study starts from a run that isn't there.
const LISTED_RUNS: usize = 5;

/// `saved` is `None` when the project's runs can't be listed.
pub(super) fn missing_run(run: &str, saved: Option<StartableRuns>) -> String {
    let missing = format!("There is no saved run `{run}` in this project.");
    match saved {
        None => missing,
        Some(saved) if saved.saved == 0 => {
            "This project has no saved runs yet. Run a study first.".into()
        }
        Some(saved) if saved.run_ids.is_empty() => {
            format!("{missing} None of its saved runs has a field that can start a study.")
        }
        Some(saved) => format!(
            "{missing} Its saved runs: `{}`.",
            saved.run_ids.join("`, `")
        ),
    }
}

pub(super) fn missing_field(
    reference: &runmat_analysis_core::InitialFieldArtifactRef,
    fields: Vec<String>,
) -> String {
    let run = &reference.artifact_id;
    let mut choices = Vec::new();
    for samples in fields.chunk_by(|a, b| catalog::split_sample(a).0 == catalog::split_sample(b).0)
    {
        match samples {
            [first, _, .., last] => choices.push(format!(
                "`{first}` to `{last}` ({} saved samples)",
                samples.len()
            )),
            few => choices.extend(few.iter().map(|id| format!("`{id}`"))),
        }
    }
    let missing = format!("Run `{run}` has no saved field `{}`.", reference.field_id);
    if choices.is_empty() {
        return format!("{missing} None of its fields can start a study.");
    }
    format!(
        "{missing} Fields that can start a study: {}.",
        choices.join(", ")
    )
}
