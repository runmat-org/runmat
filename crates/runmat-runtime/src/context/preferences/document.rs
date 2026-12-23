//! Versioned preference document, independent of execution ValueRef V2.

use super::PreferenceServiceError;
use crate::context::UserPathSetting;
use crate::execution::value_codec::{validate_durable_payload, ValueCodecError};
use runmat_execution::value::ValuePayload;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::collections::HashSet;

#[path = "document/mutation.rs"]
mod mutation;
#[cfg(not(target_arch = "wasm32"))]
pub(super) use mutation::DocumentPrepared;
pub(super) use mutation::{apply as apply_mutation, DocumentMutation, DocumentMutationError};

// V2 makes native NumericFactor DATA a required, typed part of a durable
// object rather than an ignorable JSON extension in an older reader.
pub(super) const PREFERENCE_DOCUMENT_VERSION: u32 = 2;
pub(super) type EncodedGroups = BTreeMap<String, BTreeMap<String, ValuePayload>>;

/// Indices whose first occurrence is absent from the authoritative document.
/// A repeated missing name uses its first default; later defaults are ignored.
pub(super) fn missing_default_indices(
    document: &PreferenceDocument,
    group: &str,
    names: &[String],
) -> Vec<usize> {
    let existing = document.groups.get(group);
    let mut seen = HashSet::with_capacity(names.len());
    names
        .iter()
        .enumerate()
        .filter_map(|(index, name)| {
            (seen.insert(name.as_str())
                && !existing.is_some_and(|values| values.contains_key(name)))
            .then_some(index)
        })
        .collect()
}

#[derive(Debug, thiserror::Error)]
pub(super) enum PreferenceDocumentError {
    #[error("invalid hierarchical settings document: {0}")]
    Settings(String),
    #[error("unsupported preference document version {0}")]
    Version(u32),
    #[error("invalid preference document: {0}")]
    Json(#[source] serde_json::Error),
    #[error("invalid durable preference value: {0}")]
    Value(#[source] ValueCodecError),
    #[error("invalid empty custom user path in application settings")]
    InvalidUserPath,
}

impl From<PreferenceDocumentError> for PreferenceServiceError {
    fn from(error: PreferenceDocumentError) -> Self {
        match error {
            PreferenceDocumentError::Settings(error) => Self::InvalidTransaction(error),
            PreferenceDocumentError::Version(version) => Self::UnsupportedDocumentVersion(version),
            PreferenceDocumentError::Json(source) => Self::Document(source),
            PreferenceDocumentError::Value(source) => Self::ValueEncoding(source),
            PreferenceDocumentError::InvalidUserPath => Self::InvalidStoredUserPath,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct PreferenceDocument {
    pub version: u32,
    pub groups: EncodedGroups,
    pub user_path: UserPathSetting,
    pub user_path_revision: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom_settings: Option<super::settings::StoredSettings>,
    /// Application settings share this document. Retain fields owned by other
    /// schemas (including runtime settings), without interpreting or mirroring
    /// them as durable MATLAB preference values.
    #[serde(flatten)]
    application_fields: BTreeMap<String, serde_json::Value>,
}

/// Unlike Option<T>, this discriminator never treats explicit null as absence.
/// Typed preference fields must pass their own Deserialize implementation.
enum StoredField<T> {
    Absent,
    Present(T),
}

impl<T> Default for StoredField<T> {
    fn default() -> Self {
        Self::Absent
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for StoredField<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        T::deserialize(deserializer).map(Self::Present)
    }
}

#[derive(Deserialize)]
struct StoredApplicationDocument {
    #[serde(default)]
    version: StoredField<u32>,
    #[serde(default)]
    groups: StoredField<EncodedGroups>,
    #[serde(default)]
    user_path: StoredField<UserPathSetting>,
    #[serde(default)]
    user_path_revision: StoredField<u64>,
    #[serde(default)]
    custom_settings: StoredField<super::settings::StoredSettings>,
    #[serde(flatten)]
    application_fields: BTreeMap<String, serde_json::Value>,
}

impl PreferenceDocument {
    pub fn empty() -> Self {
        Self {
            version: PREFERENCE_DOCUMENT_VERSION,
            groups: BTreeMap::new(),
            user_path: UserPathSetting::Default,
            user_path_revision: 0,
            custom_settings: None,
            application_fields: BTreeMap::new(),
        }
    }

    /// Settings-only documents contain no preference fields and hydrate empty
    /// preferences. Once any durable preference field exists, its explicit
    /// current schema version remains mandatory. Old/future schemas are never
    /// silently reinterpreted as execution V2 values.
    pub fn decode(bytes: &[u8]) -> Result<Self, PreferenceDocumentError> {
        let stored: StoredApplicationDocument =
            serde_json::from_slice(bytes).map_err(PreferenceDocumentError::Json)?;
        let document = match stored.version {
            StoredField::Absent => {
                if !matches!(stored.groups, StoredField::Absent)
                    || !matches!(stored.user_path, StoredField::Absent)
                    || !matches!(stored.user_path_revision, StoredField::Absent)
                {
                    return Err(PreferenceDocumentError::Json(
                        <serde_json::Error as serde::de::Error>::custom(
                            "preference fields require an explicit current version",
                        ),
                    ));
                }
                Self {
                    custom_settings: match stored.custom_settings {
                        StoredField::Absent => None,
                        StoredField::Present(settings) => Some(settings),
                    },
                    application_fields: stored.application_fields,
                    ..Self::empty()
                }
            }
            StoredField::Present(version) => {
                if version != PREFERENCE_DOCUMENT_VERSION {
                    return Err(PreferenceDocumentError::Version(version));
                }
                let StoredField::Present(groups) = stored.groups else {
                    return Err(PreferenceDocumentError::Json(
                        <serde_json::Error as serde::de::Error>::missing_field("groups"),
                    ));
                };
                Self {
                    version,
                    groups,
                    custom_settings: match stored.custom_settings {
                        StoredField::Absent => None,
                        StoredField::Present(settings) => Some(settings),
                    },
                    user_path: match stored.user_path {
                        StoredField::Absent => UserPathSetting::Default,
                        StoredField::Present(setting) => setting,
                    },
                    user_path_revision: match stored.user_path_revision {
                        StoredField::Absent => 0,
                        StoredField::Present(revision) => revision,
                    },
                    application_fields: stored.application_fields,
                }
            }
        };
        if matches!(&document.user_path, UserPathSetting::Custom(text) if text.is_empty()) {
            return Err(PreferenceDocumentError::InvalidUserPath);
        }
        for values in document.groups.values() {
            for payload in values.values() {
                validate_durable_payload(payload).map_err(PreferenceDocumentError::Value)?;
            }
        }
        if let Some(settings) = &document.custom_settings {
            settings
                .validate()
                .map_err(PreferenceDocumentError::Settings)?;
        }
        Ok(document)
    }

    pub fn encode(&self) -> Result<Vec<u8>, PreferenceDocumentError> {
        if self.version != PREFERENCE_DOCUMENT_VERSION {
            return Err(PreferenceDocumentError::Version(self.version));
        }
        if let Some(settings) = &self.custom_settings {
            settings
                .validate()
                .map_err(PreferenceDocumentError::Settings)?;
        }
        serde_json::to_vec(self).map_err(PreferenceDocumentError::Json)
    }
}

impl Default for PreferenceDocument {
    fn default() -> Self {
        Self::empty()
    }
}

#[cfg(test)]
#[path = "document_tests.rs"]
mod tests;
