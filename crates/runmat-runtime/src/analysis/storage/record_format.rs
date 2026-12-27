//! Stored record formats, the results earlier formats still open, and what those may be used for.
//!
//! A stored run record authenticates its content by re-serializing the typed run metadata and
//! comparing the digests it recorded. Each change to a persisted type bumps
//! `ARTIFACT_SCHEMA_VERSION` (and the frequency record versions when the study step record
//! changes), so a record says which types wrote it. The `shape` test module pins the persisted
//! shape each version names.
//!
//! An earlier format listed here opens for viewing: its types differ from today's only by fields
//! that are left out when empty, so the record still reproduces both of its digests and is
//! checked exactly like a current one. The saved results under `tests/saved-results` prove it
//! for each release. A viewed record is never rewritten, stays out of retention and object
//! reclamation, and is refused where a result stands for what this version would solve:
//! comparison, assessment and the start of another calculation.
use std::fmt;

use serde::{Deserialize, Serialize};

use super::AnalysisRunResult;

/// The formats one kind of record can have.
struct RecordFormats {
    current: &'static str,
    /// Earlier formats that open for viewing, with the RunMat versions that wrote them.
    viewable: &'static [(&'static str, &'static str)],
}

/// A format only builds between releases wrote. Those builds carry the version number of the
/// release before or after them, so the name listed for the format replaces the writer's.
const PREVIEW_FORMAT: &str = "analysis_run_artifact/2026-12-004";

const FORMATS: [RecordFormats; 3] = [
    RecordFormats {
        current: super::ARTIFACT_SCHEMA_VERSION,
        viewable: &[
            (PREVIEW_FORMAT, "0.7.9 preview"),
            ("analysis_run_artifact/2026-12-003", "0.7.8"),
            ("analysis_run_artifact/2026-12-002", "0.7.5 to 0.7.7"),
        ],
    },
    RecordFormats {
        current: super::frequency::FREQUENCY_ARTIFACT_SCHEMA_VERSION,
        viewable: &[(
            "analysis_structural_frequency_artifact/2026-12-001",
            "0.7.5 to 0.7.8",
        )],
    },
    RecordFormats {
        current: super::frequency_sample::ACOUSTIC_FREQUENCY_ARTIFACT_SCHEMA_VERSION,
        viewable: &[(
            "analysis_acoustic_frequency_artifact/2026-12-001",
            "0.7.5 to 0.7.8",
        )],
    },
];

/// Formats of released versions that this runtime does not open, with those versions.
const CLOSED_FORMATS: [(&str, &str); 7] = [
    ("analysis_run_artifact/2026-11-002", "0.7.2, 0.7.3 or 0.7.4"),
    (
        "analysis_structural_frequency_artifact/2026-11-001",
        "0.7.2, 0.7.3 or 0.7.4",
    ),
    (
        "analysis_acoustic_frequency_artifact/2026-11-001",
        "0.7.2, 0.7.3 or 0.7.4",
    ),
    ("analysis_run_artifact/2026-09-002", "0.7.1"),
    (
        "analysis_structural_frequency_artifact/2026-09-001",
        "0.7.1",
    ),
    ("analysis_acoustic_frequency_artifact/2026-10-001", "0.7.1"),
    ("analysis_run_artifact/v1", "0.6"),
];

/// The RunMat version a new record names as its writer.
pub(in crate::analysis::storage) fn writer_version() -> Option<String> {
    Some(env!("CARGO_PKG_VERSION").to_owned())
}

/// Which RunMat saved a stored result, and whether this version only shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultOrigin {
    /// The version that saved the result, or the versions that wrote its format when the record
    /// does not name a released one.
    pub runmat_version: String,
    /// The format of the stored record.
    pub record_format: String,
    /// The record has an earlier format: its values can be read, plotted and exported, but not
    /// compared with, assessed as, or continued by results of this version.
    pub view_only: bool,
}

impl ResultOrigin {
    /// The origin of a record in a format this runtime reads, `None` for any other format.
    pub(in crate::analysis::storage) fn of(
        record_format: &str,
        writer: Option<&str>,
    ) -> Option<Self> {
        FORMATS.iter().find_map(|formats| {
            let (view_only, versions) = if formats.current == record_format {
                (false, "unknown")
            } else {
                let (_, versions) = formats
                    .viewable
                    .iter()
                    .find(|(viewable, _)| *viewable == record_format)?;
                (true, *versions)
            };
            let writer = writer.filter(|_| record_format != PREVIEW_FORMAT);
            Some(Self {
                runmat_version: writer.unwrap_or(versions).to_owned(),
                record_format: record_format.to_owned(),
                view_only,
            })
        })
    }

    /// Refuses `action` for a result this version only shows.
    pub(in crate::analysis) fn admit(&self, run_id: &str, action: ResultUse) -> Result<(), String> {
        if self.view_only {
            Err(format!(
                "result `{run_id}` was saved by RunMat {} and can be viewed, plotted and \
                 exported, but {action}; run the study again with this version to do that",
                self.runmat_version
            ))
        } else {
            Ok(())
        }
    }
}

/// A use of a stored result that needs it to be what this version solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::analysis) enum ResultUse {
    Compare,
    Assess,
    Continue,
    Extend,
}

impl fmt::Display for ResultUse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Compare => "it cannot be compared with another result",
            Self::Assess => "it cannot be checked against acceptance criteria",
            Self::Continue => "it cannot start another calculation",
            Self::Extend => "nothing can be added to it",
        })
    }
}

/// Whether `schema_version` is `current` or an earlier format of the same record that opens for
/// viewing.
pub(in crate::analysis::storage) fn reads(current: &str, schema_version: &str) -> bool {
    FORMATS
        .iter()
        .find(|formats| formats.current == current)
        .is_some_and(|formats| {
            formats.current == schema_version
                || formats
                    .viewable
                    .iter()
                    .any(|(viewable, _)| *viewable == schema_version)
        })
}

/// The current format of the record kind that `schema_version` names, when this runtime reads it.
pub(in crate::analysis::storage) fn current_for(schema_version: &str) -> Option<&'static str> {
    FORMATS
        .iter()
        .map(|formats| formats.current)
        .find(|current| reads(current, schema_version))
}

/// The refusal for anything saved in a format that a later version introduced.
pub const SAVED_BY_A_NEWER_VERSION: &str =
    "A newer version of RunMat saved this result. Update RunMat to open it.";

/// `message` after the `kind` of the refusal. A result of a newer version is neither invalid nor
/// damaged, so its refusal stands alone.
pub(in crate::analysis) fn refusal(kind: &str, message: &str) -> String {
    if message == SAVED_BY_A_NEWER_VERSION {
        message.to_owned()
    } else {
        format!("{kind}: {message}")
    }
}

/// Whether a stored format number is above `known`, the highest this version reads. A missing
/// number and one that is no whole number are damage, which the reader reports itself.
pub(in crate::analysis) fn is_newer_number(stored: Option<&serde_json::Value>, known: u16) -> bool {
    stored
        .and_then(serde_json::Value::as_u64)
        .is_some_and(|number| number > u64::from(known))
}

/// Whether the `schema_version` of a stored JSON document is above `known`. It is read before
/// the rest, which may hold entries this version does not know.
pub fn saved_by_a_newer_version(document: &[u8], known: u16) -> bool {
    #[derive(Deserialize)]
    struct Numbered {
        schema_version: serde_json::Value,
    }
    serde_json::from_slice::<Numbered>(document)
        .is_ok_and(|numbered| is_newer_number(Some(&numbered.schema_version), known))
}

/// The refusal for a stored result whose record format this runtime does not read.
pub(in crate::analysis) fn stored_by_another_version(schema_version: &str) -> String {
    const ADVICE: &str = "Run the study again, or open the result in the version that saved it.";
    if let Some((_, versions)) = CLOSED_FORMATS
        .iter()
        .find(|(format, _)| *format == schema_version)
    {
        return format!(
            "This result was saved by RunMat {versions}, and this version can't open it. {ADVICE}"
        );
    }
    if is_newer(schema_version) {
        return SAVED_BY_A_NEWER_VERSION.to_owned();
    }
    format!(
        "This result was saved in a format that this version doesn't know ({schema_version}). \
         {ADVICE}"
    )
}

/// Whether a format's own number, `<year>-<month>-<revision>`, follows the number of the current
/// format of the same record.
fn is_newer(schema_version: &str) -> bool {
    fn number(format: &str) -> Option<(&str, [u32; 3])> {
        let (record, number) = format.split_once('/')?;
        let mut parts = number.split('-').map(|part| {
            part.bytes()
                .all(|byte| byte.is_ascii_digit())
                .then(|| part.parse().ok())?
        });
        let number = [parts.next()??, parts.next()??, parts.next()??];
        parts.next().is_none().then_some((record, number))
    }
    let Some((record, version)) = number(schema_version) else {
        return false;
    };
    FORMATS.iter().any(|formats| {
        number(formats.current)
            .is_some_and(|(current, latest)| current == record && version > latest)
    })
}

/// The format of a stored record that this runtime does not write, or `None` for a current
/// record and for bytes that name no format.
pub(in crate::analysis::storage) fn other_version(bytes: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct Format {
        schema_version: String,
    }
    let Format { schema_version } = serde_json::from_slice(bytes).ok()?;
    (!FORMATS
        .iter()
        .any(|formats| formats.current == schema_version))
    .then_some(schema_version)
}

/// A stored result a list cannot show: another version's format, or an earlier format's record
/// that fails its checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnreadableResult {
    pub run_id: String,
    pub record_format: String,
    pub reason: String,
}

impl UnreadableResult {
    /// Reports a record in another format that failed with `error`. Any other record keeps
    /// `error`.
    pub(in crate::analysis::storage) fn of(
        run_id: &str,
        bytes: &[u8],
        error: String,
    ) -> Result<Self, String> {
        match other_version(bytes) {
            Some(record_format) => Ok(Self {
                run_id: run_id.to_owned(),
                record_format,
                reason: error,
            }),
            None => Err(error),
        }
    }
}

impl super::PersistedAnalysisArtifact {
    pub(in crate::analysis::storage) fn origin(&self) -> Option<ResultOrigin> {
        let (format, writer) = match self {
            Self::Standard(run) => (&run.schema_version, &run.runmat_version),
            Self::StructuralFrequency(run) => (&run.schema_version, &run.runmat_version),
            Self::AcousticFrequency(run) => (&run.schema_version, &run.runmat_version),
        };
        ResultOrigin::of(format, writer.as_deref())
    }

    /// Refuses `action` for a record this version only shows.
    pub(in crate::analysis::storage) fn admit(
        &self,
        run_id: &str,
        action: ResultUse,
    ) -> Result<(), String> {
        self.origin()
            .map_or(Ok(()), |origin| origin.admit(run_id, action))
    }
}

/// The stored runs a list shows and the stored results it cannot open.
#[derive(Debug, Clone, Default)]
pub struct StoredRunList {
    /// Run metadata without field values, with the version that saved it.
    pub runs: Vec<(AnalysisRunResult, ResultOrigin)>,
    pub unreadable: Vec<UnreadableResult>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preview_result_is_named_a_preview_whatever_version_its_build_carried() {
        for writer in [None, Some("0.7.8"), Some("0.7.9")] {
            let origin = ResultOrigin::of(PREVIEW_FORMAT, writer).unwrap();
            assert!(origin.view_only);
            assert_eq!(
                origin.admit("run", ResultUse::Compare).unwrap_err(),
                "result `run` was saved by RunMat 0.7.9 preview and can be viewed, plotted and \
                 exported, but it cannot be compared with another result; run the study again \
                 with this version to do that"
            );
        }
        let released = ResultOrigin::of("analysis_run_artifact/2026-12-002", Some("0.7.6"));
        assert_eq!(released.unwrap().runmat_version, "0.7.6");
    }

    #[test]
    fn a_refusal_says_what_the_format_tells() {
        for (format, refusal) in [
            (
                "analysis_run_artifact/2026-11-002",
                "This result was saved by RunMat 0.7.2, 0.7.3 or 0.7.4, and this version can't \
                 open it. Run the study again, or open the result in the version that saved it.",
            ),
            (
                "analysis_run_artifact/2026-12-001",
                "This result was saved in a format that this version doesn't know \
                 (analysis_run_artifact/2026-12-001). Run the study again, or open the result \
                 in the version that saved it.",
            ),
            (
                "analysis_run_artifact/2027-01-001",
                "A newer version of RunMat saved this result. Update RunMat to open it.",
            ),
        ] {
            assert_eq!(stored_by_another_version(format), refusal);
        }
        for format in FORMATS.iter().map(|formats| formats.current) {
            assert!(!is_newer(format), "{format}");
        }
        // Each record kind counts for itself.
        assert!(is_newer(
            "analysis_structural_frequency_artifact/2026-12-003"
        ));
        for unknown in [
            "analysis_run_artifact/v9",
            "analysis_run_artifact/2027-01",
            "analysis_run_artifact/2027-01-001-draft",
            "another_artifact/2027-01-001",
        ] {
            assert!(!is_newer(unknown), "{unknown}");
        }
    }
}

#[cfg(test)]
pub(in crate::analysis) mod shape;
