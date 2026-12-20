//! Stream authenticated catalog objects into shared immutable binary storage.
//! Numerical admission belongs to the source owner; transport checks remain here.
use crate::analysis::storage::{AnalysisPublicationBuilder, AnalysisPublicationError};
use runmat_execution::{
    value::{PublishedObjectCatalog, PublishedObjectSource},
    Digest,
};

pub(in crate::analysis) fn persist_objects(
    source: &impl PublishedObjectSource,
    catalog: &PublishedObjectCatalog,
    definition: Digest,
    staging: &AnalysisPublicationBuilder,
) -> Result<Vec<String>, AnalysisPublicationError> {
    catalog.validate().map_err(|error| error.to_string())?;
    let _source_phase = staging.begin_source_phase()?;
    staging.require_source_objects(&catalog.objects)?;
    staging.persist_catalog_objects(definition, &catalog.objects, |reference| {
        Ok(source.read_verified(reference)?)
    })
}

#[cfg(test)]
mod tests;
