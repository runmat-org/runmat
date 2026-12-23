use super::{
    lease_source_context_with_lexical_file, source_info_in_context, DigestStream,
    RuntimeSourceLease, SourceIdExhausted, SourceInfo,
};
use runmat_types::SourceId;
use std::sync::Arc;

/// File identity inherited by dynamically evaluated source.
///
/// Dynamic text has its own source name and text for diagnostics, while
/// file-oriented introspection continues to describe the file whose lexical
/// workspace is evaluating that text.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(super) struct SourceFileIdentity {
    name: Arc<str>,
    fullpath_name: Option<Arc<str>>,
}

#[derive(Debug)]
pub enum NestedSourceIdentityError {
    SourceUnavailable(SourceId),
    Exhausted(SourceIdExhausted),
}

impl std::fmt::Display for NestedSourceIdentityError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SourceUnavailable(source_id) => write!(
                formatter,
                "lexical source identity {} is unavailable in the selected runtime",
                source_id.0
            ),
            Self::Exhausted(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for NestedSourceIdentityError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SourceUnavailable(_) => None,
            Self::Exhausted(error) => Some(error),
        }
    }
}

impl SourceInfo {
    pub fn lexical_file_name(&self) -> &str {
        self.lexical_file
            .as_ref()
            .map_or(self.name.as_ref(), |file| file.name.as_ref())
    }

    pub fn lexical_file_fullpath_name(&self) -> Option<&str> {
        match &self.lexical_file {
            Some(file) => file.fullpath_name.as_deref(),
            None => self.fullpath_name.as_deref(),
        }
    }

    pub(super) fn lexical_file_identity(&self) -> SourceFileIdentity {
        self.lexical_file
            .clone()
            .unwrap_or_else(|| SourceFileIdentity {
                name: Arc::clone(&self.name),
                fullpath_name: self.fullpath_name.clone(),
            })
    }
}

pub(super) fn update_identity_digest(info: &SourceInfo, digest: &mut DigestStream) {
    match &info.lexical_file {
        Some(file) => {
            digest.update(&[1]);
            for field in [Some(file.name.as_ref()), file.fullpath_name.as_deref()] {
                match field {
                    Some(value) => {
                        digest.update(&[1]);
                        digest.update(&(value.len() as u64).to_le_bytes());
                        digest.update(value.as_bytes());
                    }
                    None => digest.update(&[0]),
                }
            }
        }
        None => digest.update(&[0]),
    }
}

/// Issue identity for source text evaluated within the selected runtime's
/// current lexical file. The dynamic source remains distinct in diagnostics;
/// only file-oriented introspection inherits the caller's file identity.
pub fn lease_nested_source_context_in_context(
    runtime: &crate::context::RuntimeContext,
    name: impl Into<Arc<str>>,
    text: impl Into<Arc<str>>,
    lexical_source_id: Option<SourceId>,
) -> Result<RuntimeSourceLease, NestedSourceIdentityError> {
    let lexical_file = lexical_source_id
        .map(|source_id| {
            source_info_in_context(runtime, source_id)
                .map(|source| source.lexical_file_identity())
                .ok_or(NestedSourceIdentityError::SourceUnavailable(source_id))
        })
        .transpose()?;
    lease_source_context_with_lexical_file(runtime, name, None, text, lexical_file)
        .map_err(NestedSourceIdentityError::Exhausted)
}

#[cfg(test)]
mod tests;
