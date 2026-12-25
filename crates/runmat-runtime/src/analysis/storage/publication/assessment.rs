//! Admit assessment copies beside original preparation and staged physical artifacts.
use super::*;
use crate::analysis::storage::field_reader::{field_page_from_artifact, whole_field};

impl AnalysisPublicationBuilder {
    /// The staged run's per-mode scalar field of `quantity`, for an assessment on a per-mode
    /// output: the values the run computed, held since [`Self::stage_run`]. The field's chunks
    /// have already streamed to the spill, so the staging store has no page to read.
    pub(in crate::analysis) fn load_mode_values(
        &self,
        run_id: &str,
        quantity: runmat_analysis_core::ObservationQuantity,
        maximum_values: usize,
    ) -> Result<Option<crate::analysis::storage::ModeValues>, AssessmentStoreError> {
        validate_run_id_token(run_id).map_err(AssessmentStoreError::Invalid)?;
        let staged = self
            .mode_fields
            .read()
            .map_err(|_| AssessmentStoreError::Invalid("staged mode lock poisoned".into()))?;
        let Some(fields) = staged.get(run_id) else {
            return Ok(None);
        };
        let Some(field) = super::super::assessment::select_mode_field(fields, quantity)? else {
            return Ok(None);
        };
        let values = field.as_host_f64().ok_or_else(|| {
            AssessmentStoreError::Invalid(format!(
                "per-mode field `{}` holds no host values",
                field.field_id
            ))
        })?;
        if values.len() > maximum_values {
            return Err(AssessmentStoreError::ResourceLimit);
        }
        Ok(Some(crate::analysis::storage::ModeValues {
            field_id: field.field_id.clone(),
            values: values.to_vec(),
        }))
    }

    /// Every number of the staged run's field `field_id`, read back from where staging wrote it.
    pub(in crate::analysis) fn load_field_values(
        &self,
        run_id: &str,
        field_id: &str,
    ) -> Result<Option<Vec<f64>>, AssessmentStoreError> {
        validate_run_id_token(run_id).map_err(AssessmentStoreError::Invalid)?;
        let runs = self
            .store
            .runs
            .read()
            .map_err(|_| AssessmentStoreError::Invalid("staging lock poisoned".into()))?;
        let Some(PersistedAnalysisArtifact::Standard(run)) = runs.get(run_id) else {
            return Ok(None);
        };
        self.read_staged_chunks(|read| {
            whole_field(
                |selection, options| field_page_from_artifact(run, selection, options, read),
                field_id,
            )
        })
        .map_err(AssessmentStoreError::Invalid)
    }

    /// Hold the run's per-mode scalar fields with their values for assessment at publication,
    /// charged to the staging budget before they are kept.
    pub(super) fn stage_mode_fields(
        &self,
        run: &AnalysisRunResult,
    ) -> Result<(), AnalysisPublicationError> {
        let fields = run
            .run
            .fields
            .iter()
            .filter(|field| {
                super::super::assessment::is_mode_scalar(field) && field.as_host_f64().is_some()
            })
            .cloned()
            .collect::<Vec<_>>();
        if fields.is_empty() {
            return Ok(());
        }
        self.admit(resident(&fields, self.maximum_bytes)?)
            .map_err(|error| error.context("per-mode fields held for assessment"))?;
        self.mode_fields
            .write()
            .map_err(|_| "staged mode lock poisoned")?
            .insert(run.run_id.clone(), fields);
        Ok(())
    }

    /// Bytes of the per-mode fields held for assessment, counted as retained staging bytes.
    pub(super) fn staged_mode_field_bytes(&self) -> Result<u64, AnalysisPublicationError> {
        let staged = self
            .mode_fields
            .read()
            .map_err(|_| "staged mode lock poisoned")?;
        if staged.is_empty() {
            return Ok(0);
        }
        resident(&*staged, self.maximum_bytes)
    }

    /// Snapshot a remaining phase allowance; manifest admission freezes the inventory.
    /// The evaluator reuses this bound rather than rescanning full fields for every report.
    pub(in crate::analysis) fn assessment_workspace_limit(
        &self,
    ) -> Result<u64, AnalysisPublicationError> {
        if !*self
            .admission
            .lock()
            .map_err(|_| "staging admission lock poisoned")?
        {
            return Err("assessment workspace requires a frozen publication inventory".into());
        }
        let retained = resources::retained(
            &*self
                .store
                .runs
                .read()
                .map_err(|_| "staging lock poisoned")?,
            &*self
                .store
                .chunks
                .read()
                .map_err(|_| "staging lock poisoned")?,
            &*self
                .store
                .observations
                .read()
                .map_err(|_| "staging lock poisoned")?,
            self.maximum_bytes,
        )?
        .checked_add(self.staged_mode_field_bytes()?)
        .ok_or_else(|| AnalysisPublicationError::ResourceLimit {
            message: "assessment phase reservation overflow".into(),
        })?;
        let fixed = retained
            .checked_add(self.preparation_resident_bytes)
            .ok_or_else(|| AnalysisPublicationError::ResourceLimit {
                message: "assessment phase reservation overflow".into(),
            })?;
        self.maximum_bytes
            .checked_sub(fixed)
            .filter(|remaining| *remaining > 0)
            .ok_or_else(|| AnalysisPublicationError::ResourceLimit {
                message: "assessment phase exceeds captured publication allowance".into(),
            })
    }
    pub(in crate::analysis) fn load_assessment_metadata_admitted(
        &self,
        run_id: &str,
        maximum_bytes: u64,
        retained_workspace_bytes: u64,
    ) -> Result<Option<AssessmentRunEvidence>, AssessmentStoreError> {
        validate_run_id_token(run_id).map_err(AssessmentStoreError::Invalid)?;
        {
            let runs = self
                .store
                .runs
                .read()
                .map_err(|_| AssessmentStoreError::Invalid("staging lock poisoned".into()))?;
            if let Some(PersistedAnalysisArtifact::Standard(run)) = runs.get(run_id) {
                // Borrow the same original projection copied by the store, before cloning.
                let required = resident(
                    &(
                        &run.metadata.run.identity,
                        run.metadata.numerically_acceptable,
                        &run.metadata.observation_scalars,
                        run.metadata
                            .transient_results
                            .as_ref()
                            .map(|transient| &transient.time_points_s),
                        run.metadata
                            .thermal_results
                            .as_ref()
                            .map(|thermal| &thermal.time_points_s),
                    ),
                    self.maximum_bytes,
                )?;
                let total = retained_workspace_bytes
                    .checked_add(required)
                    .ok_or(AssessmentStoreError::ResourceLimit)?;
                // Release the borrowed record guard before the common admission takes locks.
                drop(runs);
                self.admit(total)?;
            } else {
                drop(runs);
                self.admit(retained_workspace_bytes)?;
            }
        }
        let available = self
            .assessment_workspace_limit()?
            .checked_sub(retained_workspace_bytes)
            .ok_or(AssessmentStoreError::ResourceLimit)?;
        let result =
            self.store
                .load_assessment_metadata_with_workspace(run_id, maximum_bytes, available)?;
        // Catalog-backed extraction still owns its existing encoded/decode limits. The
        // returned metadata joins cumulative admission before entering the evaluator cache.
        let additional = resident(&result, self.maximum_bytes)?;
        self.admit(
            retained_workspace_bytes
                .checked_add(additional)
                .ok_or(AssessmentStoreError::ResourceLimit)?,
        )?;
        Ok(result)
    }
}
