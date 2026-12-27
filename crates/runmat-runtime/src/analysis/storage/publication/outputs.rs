//! The outputs a saved study defines, read from its publication.
//!
//! A run's record holds the values of an output but not its reduction or its region. The
//! publication's manifest names both. Most of a manifest is the compiled study, which this
//! reader passes over.
use super::*;
use runmat_analysis_core::{AnalysisProcedure, ObservationRequest};
use serde::de::IgnoredAny;
use std::collections::VecDeque;
use std::sync::Mutex;

/// The outputs of the study step that produced a run.
pub struct RunOutputs {
    procedure: AnalysisProcedure,
    outputs: Vec<ObservationRequest>,
}

impl RunOutputs {
    /// The unit of the values stored under `field_id`, when it is an output of the step.
    pub(in crate::analysis) fn unit(&self, field_id: &str) -> Option<String> {
        runmat_analysis_fea::output_unit(
            self.procedure,
            self.outputs.iter().filter_map(ObservationRequest::spec),
            field_id,
        )
    }
}

/// The outputs of every run of one publication, by run id.
type StudyOutputs = HashMap<String, Arc<RunOutputs>>;

#[derive(serde::Deserialize)]
struct SavedStudy {
    public_run: SavedRuns,
}

#[derive(serde::Deserialize)]
struct SavedRuns {
    steps: Vec<SavedStep>,
}

#[derive(serde::Deserialize)]
struct SavedStep {
    run_id: String,
    procedure_step: SavedProcedureStep,
}

/// Kept as values: another version can write an entry this one does not know, and then only
/// that output is without a unit.
#[derive(serde::Deserialize)]
struct SavedProcedureStep {
    procedure: serde_json::Value,
    observations: Vec<serde_json::Value>,
}

impl SavedStudy {
    fn outputs(self) -> StudyOutputs {
        self.public_run
            .steps
            .into_iter()
            .filter_map(|step| {
                let outputs = RunOutputs {
                    procedure: serde_json::from_value(step.procedure_step.procedure).ok()?,
                    outputs: step
                        .procedure_step
                        .observations
                        .into_iter()
                        .filter_map(|output| serde_json::from_value(output).ok())
                        .collect(),
                };
                Some((step.run_id, Arc::new(outputs)))
            })
            .collect()
    }
}

/// A publication and the length of its manifest: a file cut short is read again and refused.
type ReadManifest = (Digest, u64);

/// Outputs of the publications read last. An identity names one manifest for good, so an entry
/// stays right across stores and across the snapshots a cloud project is read through.
static READ: Mutex<VecDeque<(ReadManifest, Arc<StudyOutputs>)>> = Mutex::new(VecDeque::new());
const KEPT_PUBLICATIONS: usize = 8;

fn kept(manifest: ReadManifest) -> Option<Arc<StudyOutputs>> {
    let read = READ.lock().ok()?;
    let (_, outputs) = read.iter().find(|(known, _)| *known == manifest)?;
    Some(Arc::clone(outputs))
}

fn keep(manifest: ReadManifest, outputs: &Arc<StudyOutputs>) {
    if let Ok(mut read) = READ.lock() {
        read.retain(|(known, _)| *known != manifest);
        if read.len() == KEPT_PUBLICATIONS {
            read.pop_front();
        }
        read.push_back((manifest, Arc::clone(outputs)));
    }
}

/// `None` when the run belongs to no study or the study was not copied with it.
pub(in crate::analysis::storage) fn from_filesystem(
    store: &access::FilesystemAccess<'_>,
    run_id: &str,
) -> Result<Option<Arc<RunOutputs>>, AnalysisPublicationError> {
    let Some(identity) = store.publication_owner(run_id)? else {
        return Ok(None);
    };
    let path = filesystem::directory(store, identity).join("manifest.json");
    let manifest = match store.fs_symlink_metadata(&path) {
        Ok(metadata) => (identity, metadata.len()),
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(AnalysisPublicationError::from_io(error)),
    };
    if let Some(outputs) = kept(manifest) {
        return Ok(outputs.get(run_id).cloned());
    }
    let Some(bytes) = store
        .read_bounded_artifact(&path, store.remaining_bytes())
        .map_err(AnalysisPublicationError::from)?
    else {
        return Ok(None);
    };
    let study: SavedStudy = serde_json::from_slice(&bytes).map_err(|error| {
        AnalysisPublicationError::from(error).context("failed to read the saved study of a run")
    })?;
    let outputs = Arc::new(study.outputs());
    keep(manifest, &outputs);
    Ok(outputs.get(run_id).cloned())
}

pub(in crate::analysis::storage) fn from_memory(
    store: &InMemoryAnalysisArtifactStore,
    run_id: &str,
) -> Result<Option<Arc<RunOutputs>>, String> {
    let owners = store
        .publication_runs
        .read()
        .map_err(|_| "publication ownership lock poisoned")?;
    let Some(identity) = owners.get(run_id).copied() else {
        return Ok(None);
    };
    drop(owners);
    let publications = store
        .publications
        .read()
        .map_err(|_| "publication lock poisoned")?;
    let Some(bytes) = publications.get(&identity) else {
        return Ok(None);
    };
    let manifest = (identity, bytes.len() as u64);
    if let Some(outputs) = kept(manifest) {
        return Ok(outputs.get(run_id).cloned());
    }
    let (_, study): (IgnoredAny, SavedStudy) =
        serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
    let outputs = Arc::new(study.outputs());
    keep(manifest, &outputs);
    Ok(outputs.get(run_id).cloned())
}
