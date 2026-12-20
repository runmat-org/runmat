//! Reuse an already charged borrowed input across a source-admission boundary.
use super::*;

pub(in crate::analysis) struct PreparationReservation {
    pub(super) scope: Arc<()>,
    pub(super) resident_bytes: u64,
}

impl AnalysisPublicationBuilder {
    /// The source's inclusive allowance contains this input; its original profile
    /// is subtracted by the source. Handoff releases neither the original nor
    /// temporary copy reservations. Temporary owners end only through consuming
    /// their scoped reservation after drop; original input remains charged.
    pub(in crate::analysis) fn source_workspace_with_preparation(
        &self,
        reservation: &PreparationReservation,
        input: &impl Serialize,
    ) -> Result<u64, AnalysisPublicationError> {
        if !Arc::ptr_eq(&self.preparation_scope, &reservation.scope) {
            return Err("source input reservation belongs to another publication".into());
        }
        let bytes = typed_resident(input, self.maximum_bytes)?;
        if bytes > reservation.resident_bytes {
            return Err(AnalysisPublicationError::ResourceLimit {
                message: "source input exceeds its retained preparation reservation".into(),
            });
        }
        self.source_workspace_limit()?
            .checked_add(bytes)
            .filter(|bytes| *bytes <= self.maximum_bytes)
            .ok_or_else(|| AnalysisPublicationError::ResourceLimit {
                message: "source input handoff exceeds captured publication allowance".into(),
            })
    }
}

#[cfg(test)]
mod tests;
