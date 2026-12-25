//! Temporary typed owners have a shorter lifetime than borrowed input authority.
//! A consumed, publication-scoped token releases only those completed owners;
//! staged outputs and the original input remain charged through commit.
use super::*;
pub(in crate::analysis) struct OwnedCopyReservation {
    scope: Arc<()>,
    bytes: u64,
}
impl AnalysisPublicationBuilder {
    pub(in crate::analysis) fn admit_owned_copies(
        &mut self,
        bytes: u64,
    ) -> Result<OwnedCopyReservation, AnalysisPublicationError> {
        self.admit(bytes)?;
        self.preparation_resident_bytes = self
            .preparation_resident_bytes
            .checked_add(bytes)
            .ok_or_else(|| AnalysisPublicationError::ResourceLimit {
                message: "owned-copy storage overflow".into(),
            })?;
        Ok(OwnedCopyReservation {
            scope: self.preparation_scope.clone(),
            bytes,
        })
    }

    pub(in crate::analysis) fn admit_completion_storage(
        &mut self,
        original: u64,
        copies: u64,
    ) -> Result<(PreparationReservation, OwnedCopyReservation), AnalysisPublicationError> {
        let original_reservation = self.admit_preparation_storage(original, copies)?;
        Ok((
            original_reservation,
            OwnedCopyReservation {
                scope: self.preparation_scope.clone(),
                bytes: copies,
            },
        ))
    }
    /// Call only after every owner covered by this reservation has been dropped.
    /// The token is not Clone and cannot be reconstructed from serialized claims.
    pub(in crate::analysis) fn release_owned_copies(
        &mut self,
        reservation: OwnedCopyReservation,
    ) -> Result<(), AnalysisPublicationError> {
        if !Arc::ptr_eq(&self.preparation_scope, &reservation.scope) {
            return Err("owned copies belong to another publication".into());
        }
        self.preparation_resident_bytes = self
            .preparation_resident_bytes
            .checked_sub(reservation.bytes)
            .ok_or("owned-copy storage reservation underflow")?;
        Ok(())
    }
}
#[cfg(test)]
mod tests;
