//! Stored record formats and the refusal for a record written in another one.
//!
//! A stored run record authenticates its content by re-serializing the typed run metadata and
//! comparing the digest it recorded. A record written before a persisted type gained, lost or
//! renamed a field therefore cannot be authenticated by a later runtime. Each such change bumps
//! `ARTIFACT_SCHEMA_VERSION` (and the frequency record versions when the study step record
//! changes), so the reader refuses the old record by its format instead of reporting a digest
//! mismatch. Records are never migrated: running the study again writes the current format.
//!
//! The `shape` test module pins the persisted shape each version names.

/// The refusal for a stored result whose record format this runtime does not read.
pub(in crate::analysis) fn stored_by_another_version(schema_version: &str) -> String {
    format!(
        "this result was saved by an earlier version of RunMat (record format \
         `{schema_version}`) and cannot be opened by this version; run the study again to \
         regenerate it"
    )
}

/// The format of a stored record that names one this runtime does not read, or `None` for a
/// current record and for bytes that name no format.
pub(in crate::analysis::storage) fn other_version(bytes: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Format {
        schema_version: String,
    }
    let Format { schema_version } = serde_json::from_slice(bytes).ok()?;
    let current = [
        super::ARTIFACT_SCHEMA_VERSION,
        super::frequency::FREQUENCY_ARTIFACT_SCHEMA_VERSION,
        super::frequency_sample::ACOUSTIC_FREQUENCY_ARTIFACT_SCHEMA_VERSION,
    ];
    (!current.contains(&schema_version.as_str())).then_some(schema_version)
}

#[cfg(test)]
pub(in crate::analysis) mod shape;
