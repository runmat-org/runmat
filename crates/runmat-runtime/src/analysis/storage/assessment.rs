//! Resource admission for authenticated assessment inputs on each artifact store.
use std::io::Write;
use std::path::Path;

use runmat_analysis_core::AnalysisField;

/// Authenticated evidence shared by standard and catalog-backed numerical publications.
/// An artifact store supplies this projection after validating its own immutable format.
#[derive(serde::Serialize)]
pub struct AssessmentRunEvidence {
    pub identity: runmat_analysis_fea::AnalysisRunIdentity,
    pub numerically_acceptable: bool,
    pub observation_scalars:
        Vec<runmat_analysis_fea::results::assessment::ScalarObservationEvidence>,
    /// The run's movement warnings, as its diagnostics state them.
    pub movement_warnings: Vec<crate::analysis::assessment::MovementWarning>,
    /// The times, in seconds, that a structural or a heat run through time saved its fields at.
    pub saved_times_s: Vec<f64>,
}

impl From<&super::AnalysisRunResult> for AssessmentRunEvidence {
    fn from(run: &super::AnalysisRunResult) -> Self {
        Self {
            identity: run.run.identity.clone(),
            numerically_acceptable: run.numerically_acceptable,
            observation_scalars: run.observation_scalars.clone(),
            movement_warnings: crate::analysis::assessment::movement::of(&run.run.diagnostics),
            saved_times_s: saved_times_s(run),
        }
    }
}

/// The times at which one saved field holds all that an output reads. A heat run with a joint that
/// resists the heat has none: it saves the joint's second side in a field of its own.
fn saved_times_s(run: &super::AnalysisRunResult) -> Vec<f64> {
    if let Some(transient) = &run.transient_results {
        return transient.time_points_s.clone();
    }
    run.thermal_results
        .as_ref()
        .filter(|thermal| thermal.interface_node_ids.is_empty())
        .map(|thermal| thermal.time_points_s.clone())
        .unwrap_or_default()
}

/// One value per mode of a run's per-mode scalar field (`field.mode.<quantity>`), in mode order.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ModeValues {
    pub field_id: String,
    pub values: Vec<f64>,
}

/// The one per-mode scalar field of `quantity` among `fields`. A run publishes at most one
/// per-mode scalar field per quantity; two would make the output ambiguous, which is an
/// invalid run.
pub(in crate::analysis) fn select_mode_field<'a>(
    fields: impl IntoIterator<Item = &'a AnalysisField>,
    quantity: runmat_analysis_core::ObservationQuantity,
) -> Result<Option<&'a AnalysisField>, AssessmentStoreError> {
    let mut matching = fields
        .into_iter()
        .filter(|field| is_mode_scalar(field) && field.layout.quantity == quantity);
    let field = matching.next();
    if matching.next().is_some() {
        return Err(AssessmentStoreError::Invalid(format!(
            "run publishes two per-mode fields of {quantity:?}"
        )));
    }
    Ok(field)
}

/// Whether `field` holds one scalar per mode (`field.mode.<quantity>`).
pub(in crate::analysis) fn is_mode_scalar(field: &AnalysisField) -> bool {
    field.layout.location == runmat_analysis_core::FieldLocation::Mode
        && field.layout.value_shape == runmat_analysis_core::ObservationValueShape::Scalar
}

/// The per-mode scalar field of `quantity` that the saved run `run_id` stores in `store`,
/// read from its stored page. `None` when the run or the field is absent. Publication reads
/// the staged run's in-memory values instead
/// ([`super::AnalysisPublicationBuilder::load_mode_values`]).
pub(in crate::analysis) fn load_mode_values(
    store: &(impl super::AnalysisArtifactStore + ?Sized),
    run_id: &str,
    quantity: runmat_analysis_core::ObservationQuantity,
    maximum_values: usize,
) -> Result<Option<ModeValues>, AssessmentStoreError> {
    if let Some(origin) = store.record_origin(run_id)? {
        origin
            .admit(run_id, super::record_format::ResultUse::Assess)
            .map_err(AssessmentStoreError::Invalid)?;
    }
    let Some(inventory) = store
        .load_field_inventory(run_id)
        .map_err(AssessmentStoreError::Invalid)?
    else {
        return Ok(None);
    };
    let Some(field) = select_mode_field(&inventory, quantity)? else {
        return Ok(None);
    };
    let count = field.shape.iter().product::<usize>();
    if count > maximum_values {
        return Err(AssessmentStoreError::ResourceLimit);
    }
    let page = store
        .load_field_page(
            run_id,
            &super::AnalysisFieldSelection::new(&field.field_id, None),
            super::AnalysisFieldRequestOptions {
                offset: Some(0),
                limit: Some(count),
            },
        )
        .map_err(AssessmentStoreError::Invalid)?;
    let super::AnalysisFieldPageLookup::Page(page) = page else {
        return Err(AssessmentStoreError::Invalid(format!(
            "per-mode field `{}` named by the run inventory is not readable",
            field.field_id
        )));
    };
    let (super::AnalysisFieldPageValues::Real(values), false) = (page.values, page.truncated)
    else {
        return Err(AssessmentStoreError::Invalid(format!(
            "per-mode field `{}` is not one complete real page",
            field.field_id
        )));
    };
    Ok(Some(ModeValues {
        field_id: field.field_id.clone(),
        values,
    }))
}

#[derive(Debug, thiserror::Error)]
pub enum AssessmentStoreError {
    #[error("assessment artifact exceeds its byte budget")]
    ResourceLimit,
    #[error(transparent)]
    SavedFileTooLarge(#[from] SavedFileTooLarge),
    #[error("invalid assessment artifact: {0}")]
    Invalid(String),
}

/// A saved file that this process cannot read within the memory it may use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedFileTooLarge {
    pub content: SavedContent,
    pub path: std::path::PathBuf,
    pub file_bytes: u64,
    /// The memory that opening the file takes: the file and the values decoded from it.
    pub needed_bytes: u64,
    /// The memory the reading was allowed.
    pub available_bytes: u64,
}

/// Run records up to this size open under the estimate of one decode, which can be below what
/// opening takes: results of this size have always been opened that way and must stay readable.
/// It decides which estimate applies and refuses nothing by itself.
const ESTABLISHED_RUN_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// What a saved file holds, and what makes it smaller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SavedContent {
    /// The checked study with the material of every element.
    StudyRecord,
    /// One run's metadata, with its mode shapes and state layout.
    RunRecord,
}
impl SavedContent {
    fn name(self) -> &'static str {
        match self {
            Self::StudyRecord => "study record",
            Self::RunRecord => "run record",
        }
    }
    /// Refuse a file whose opening would pass `maximum` bytes. A run record of up to
    /// [`ESTABLISHED_RUN_RECORD_BYTES`] is held to the estimate of one decode.
    pub(super) fn admit(
        self,
        bytes: &[u8],
        maximum: u64,
    ) -> Result<(), runmat_canonical_codec::CanonicalCodecError> {
        let counted = match self {
            Self::RunRecord if bytes.len() <= ESTABLISHED_RUN_RECORD_BYTES => Self::StudyRecord,
            content => content,
        };
        counted.resident_bytes(bytes, maximum).map(|_| ())
    }
    /// The memory that opening a file with this content takes, or a refusal above `maximum`.
    /// Opening a run record holds its value tree and a second one that authenticates it, beside
    /// the text and the typed record.
    pub(super) fn resident_bytes(
        self,
        bytes: &[u8],
        maximum: u64,
    ) -> Result<u64, runmat_canonical_codec::CanonicalCodecError> {
        let limits = runmat_canonical_codec::CanonicalLimits::content_bounded(
            usize::try_from(maximum).unwrap_or(usize::MAX),
            65_536,
            64,
        );
        match self {
            Self::StudyRecord => {
                runmat_canonical_codec::json_materialization_resident_bytes_estimate(
                    bytes, limits, maximum,
                )
            }
            Self::RunRecord => runmat_canonical_codec::json_value_trees_resident_bytes_estimate(
                bytes, limits, maximum, 2,
            ),
        }
    }
    /// Memory per byte of file for a file that is not read: a study record holds mostly numbers
    /// and digests, a run record many small objects.
    fn usual_resident_ratio(self) -> u64 {
        match self {
            Self::StudyRecord => 8,
            Self::RunRecord => 32,
        }
    }
    fn make_smaller(self) -> &'static str {
        match self {
            Self::StudyRecord => "a larger element size",
            Self::RunRecord => "a larger element size or fewer modes",
        }
    }
}
impl std::fmt::Display for SavedFileTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::analysis::configuration::byte_text;
        write!(
            f,
            "The saved {} is too large to open here: its file has {}, opening it needs about \
             {} of memory, and RunMat may use {} now. The saved result is intact. Open it on a \
             computer with more memory, or run the study again with {}. File: {}",
            self.content.name(),
            byte_text(self.file_bytes),
            byte_text(self.needed_bytes),
            byte_text(self.available_bytes),
            self.content.make_smaller(),
            self.path.display(),
        )
    }
}
impl std::error::Error for SavedFileTooLarge {}

struct BoundedSize {
    remaining: u64,
    exceeded: bool,
}
impl Write for BoundedSize {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if length > self.remaining {
            self.exceeded = true;
            return Err(std::io::Error::other("artifact byte budget exceeded"));
        }
        self.remaining -= length;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(super) fn check_encoded_size(
    value: &impl serde::Serialize,
    maximum_bytes: u64,
) -> Result<(), AssessmentStoreError> {
    encoded_size(value, maximum_bytes).map(|_| ())
}

pub(super) fn encoded_size(
    value: &impl serde::Serialize,
    maximum_bytes: u64,
) -> Result<u64, AssessmentStoreError> {
    let mut writer = BoundedSize {
        remaining: maximum_bytes,
        exceeded: false,
    };
    let result = serde_json::to_writer(&mut writer, value);
    if writer.exceeded {
        return Err(AssessmentStoreError::ResourceLimit);
    }
    result.map_err(|error| AssessmentStoreError::Invalid(error.to_string()))?;
    Ok(maximum_bytes - writer.remaining)
}

pub(super) fn read_bounded_artifact(
    store: &super::access::FilesystemAccess<'_>,
    path: &Path,
    maximum_bytes: u64,
) -> Result<Option<Vec<u8>>, AssessmentStoreError> {
    let metadata = match store.fs_symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(AssessmentStoreError::Invalid(error.to_string())),
    };
    if metadata.file_type() != runmat_filesystem::FsFileType::File {
        return Err(AssessmentStoreError::Invalid(
            "artifact must be a regular file".into(),
        ));
    }
    if metadata.len() > maximum_bytes {
        return Err(AssessmentStoreError::ResourceLimit);
    }
    if metadata.len() > store.remaining_bytes() {
        return Err(AssessmentStoreError::ResourceLimit);
    }
    let bytes = store.fs_read(path).map_err(|error| {
        AssessmentStoreError::from(super::AnalysisPublicationError::from_io(error))
    })?;
    if bytes.len() as u64 > maximum_bytes {
        return Err(AssessmentStoreError::ResourceLimit);
    }
    Ok(Some(bytes))
}

/// The refusal of a saved file that does not fit: its size, the memory opening it takes, and the
/// memory allowed. A file that itself does not fit is not read, so its need is estimated from
/// its size.
pub(super) fn too_large_to_open(
    store: &super::access::FilesystemAccess<'_>,
    content: SavedContent,
    path: &Path,
    maximum_bytes: u64,
) -> AssessmentStoreError {
    let refusal = || -> Result<SavedFileTooLarge, super::AnalysisPublicationError> {
        let available_bytes = maximum_bytes.min(store.remaining_bytes());
        let file_bytes = store
            .fs_symlink_metadata(path)
            .map_err(super::AnalysisPublicationError::from_io)?
            .len();
        let needed_bytes = if file_bytes > available_bytes {
            file_bytes.saturating_mul(content.usual_resident_ratio())
        } else {
            let bytes = store
                .fs_read(path)
                .map_err(super::AnalysisPublicationError::from_io)?;
            content.resident_bytes(&bytes, u64::MAX)?
        };
        Ok(SavedFileTooLarge {
            content,
            path: path.to_path_buf(),
            file_bytes,
            needed_bytes,
            available_bytes,
        })
    };
    refusal().map_or_else(AssessmentStoreError::from, AssessmentStoreError::from)
}

/// Read one saved JSON file and decode it with `decode`. Both the file and the values decoded
/// from it must fit `maximum_bytes` and the memory left to `store`; a file that does not fit is
/// reported with its size and that allowance.
pub(super) fn read_saved_file<T>(
    store: &super::access::FilesystemAccess<'_>,
    content: SavedContent,
    path: &Path,
    maximum_bytes: u64,
    decode: impl FnOnce(&[u8]) -> Result<T, super::AnalysisPublicationError>,
) -> Result<Option<(T, u64)>, AssessmentStoreError> {
    let bytes = match read_bounded_artifact(store, path, maximum_bytes) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return Ok(None),
        Err(AssessmentStoreError::ResourceLimit) => {
            return Err(too_large_to_open(store, content, path, maximum_bytes))
        }
        Err(error) => return Err(error),
    };
    let length = bytes.len() as u64;
    match decode(&bytes).map_err(AssessmentStoreError::from) {
        Ok(value) => Ok(Some((value, length))),
        Err(AssessmentStoreError::ResourceLimit) => {
            drop(bytes);
            Err(too_large_to_open(store, content, path, maximum_bytes))
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests;
