use std::sync::Arc;

use super::{ProgramSourceBindingError, ProgramSourceRecord};

/// Bind one validated portable source map to fresh identities owned by this
/// invocation. The portable ordinals never enter the session issuer as IDs.
pub fn bind_portable_source_map_v2(
    runtime: crate::context::RuntimeContext,
    map: &runmat_execution::ExecutableSourceMapV2,
) -> Result<crate::context::RuntimeContext, PortableSourceBindingError> {
    bind_portable_source_map_v2_with_records(
        runtime,
        map,
        map.entries.iter().map(|entry| ProgramSourceRecord {
            ordinal: entry.source_id,
            name: Arc::from(entry.display_name.as_str()),
            fullpath_name: None,
            text: Arc::from(entry.text.as_str()),
        }),
    )
}

/// A host may retain an exact absolute diagnostic path locally, but portable
/// authority is the validated owner/relative/revision/text record. Check the
/// two views before issuing any runtime source identity.
pub fn bind_portable_source_map_v2_with_records(
    runtime: crate::context::RuntimeContext,
    map: &runmat_execution::ExecutableSourceMapV2,
    records: impl IntoIterator<Item = ProgramSourceRecord>,
) -> Result<crate::context::RuntimeContext, PortableSourceBindingError> {
    let admitted = super::ValidatedPortableSourceMap::new(Arc::new(map.clone()))
        .map_err(PortableSourceBindingError::Contract)?;
    let records = records.into_iter().collect::<Vec<_>>();
    if records.len() != map.entries.len()
        || records.iter().zip(&map.entries).any(|(record, entry)| {
            record.ordinal != entry.source_id
                || record.name.as_ref() != entry.display_name
                || record.text.as_ref() != entry.text
        })
    {
        return Err(PortableSourceBindingError::RecordMismatch);
    }
    let mut runtime = runtime
        .with_program_sources(records)
        .map_err(PortableSourceBindingError::Issue)?;
    runtime
        .retain_portable_program_source_map(&admitted)
        .map_err(PortableSourceBindingError::Provenance)?;
    Ok(runtime)
}

/// Attach a one-source portable product to the exact source lease already
/// issued for dynamic evaluation. Neither the source ID nor its text is
/// reissued, and the validated record must match that lease before mutation.
pub fn bind_portable_source_map_v2_with_existing_lease(
    runtime: crate::context::RuntimeContext,
    map: &runmat_execution::ExecutableSourceMapV2,
    lease: super::RuntimeSourceLease,
) -> Result<crate::context::RuntimeContext, PortableSourceBindingError> {
    let admitted = super::ValidatedPortableSourceMap::new(Arc::new(map.clone()))
        .map_err(PortableSourceBindingError::Contract)?;
    let [record] = map.entries.as_slice() else {
        return Err(PortableSourceBindingError::RecordMismatch);
    };
    let info = lease.source_info();
    if info.name.as_ref() != record.display_name || info.text.as_ref() != record.text {
        return Err(PortableSourceBindingError::RecordMismatch);
    }
    let mut runtime = runtime
        .with_existing_program_source(record.source_id, lease)
        .map_err(PortableSourceBindingError::Issue)?;
    runtime
        .retain_portable_program_source_map(&admitted)
        .map_err(PortableSourceBindingError::Provenance)?;
    Ok(runtime)
}

#[derive(Debug)]
pub enum PortableSourceBindingError {
    Contract(runmat_execution::ContractError),
    RecordMismatch,
    Issue(ProgramSourceBindingError),
    Provenance(super::PortableSourceIdentityError),
}

impl std::fmt::Display for PortableSourceBindingError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Contract(error) => write!(formatter, "invalid source map: {error}"),
            Self::RecordMismatch => {
                formatter.write_str("local source records differ from the validated portable map")
            }
            Self::Issue(error) => write!(formatter, "cannot bind source map: {error}"),
            Self::Provenance(error) => {
                write!(formatter, "cannot retain source provenance: {error}")
            }
        }
    }
}

impl std::error::Error for PortableSourceBindingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Contract(error) => Some(error),
            Self::RecordMismatch => None,
            Self::Issue(error) => Some(error),
            Self::Provenance(error) => Some(error),
        }
    }
}

#[cfg(test)]
#[path = "portable_tests.rs"]
mod tests;
