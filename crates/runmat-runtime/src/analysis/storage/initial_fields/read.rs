use super::*;
use runmat_canonical_codec::{profile_serialized, CanonicalLimits};

struct Values(usize);
impl Serialize for Values {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(std::iter::repeat_n(f64::MAX, self.0))
    }
}
pub(in crate::analysis::storage) fn workspace(
    field: &PersistedFieldArtifact,
    maximum: u64,
) -> Result<u64, AnalysisPublicationError> {
    let values = checked_element_count(&field.shape)?;
    let profile = profile_serialized(
        &Values(values),
        CanonicalLimits::content_bounded(
            usize::try_from(maximum).map_err(|_| "field read ceiling exceeds address space")?,
            65_536,
            64,
        ),
    )?;
    // Original byte payload, decoded values and exact content/manifest construction coexist.
    profile
        .materialization_resident_bytes_estimate
        .checked_mul(4)
        .filter(|n| *n <= maximum)
        .ok_or_else(|| AnalysisPublicationError::ResourceLimit {
            message: "original field construction exceeds its remaining read ceiling".into(),
        })
}
fn source_workspace(
    source: &catalog::OriginalFieldSource<'_>,
    maximum: u64,
) -> Result<u64, AnalysisPublicationError> {
    let field = workspace(source.field.payload, maximum)?;
    let Some(side) = &source.second_side else {
        return Ok(field);
    };
    // Both sides stay resident in one binding.
    Ok(field + workspace(side.payload, maximum - field)?)
}

fn reconstruct(
    run_id: &str,
    source: &catalog::OriginalFieldSource<'_>,
    mut read: impl FnMut(Digest) -> Result<Option<Vec<u8>>, String>,
) -> Result<InitialFieldBinding, AnalysisPublicationError> {
    let artifact = saved_artifact(source.catalog, &source.field, &mut read)?;
    let reference = runmat_analysis_core::InitialFieldArtifactRef {
        artifact_id: run_id.into(),
        content_digest: artifact.identity().digest().to_string(),
        topology_digest: artifact.topology_digest.to_string(),
        field_id: source.field.payload.field_id.clone(),
    };
    let binding = InitialFieldBinding::new(reference, artifact).map_err(|e| e.to_string())?;
    let Some(side) = &source.second_side else {
        return Ok(binding);
    };
    let side = saved_artifact(source.catalog, side, &mut read)?;
    binding
        .with_second_side(side)
        .map_err(|e| e.to_string().into())
}

fn saved_artifact(
    catalog: &RecoveredFieldArtifactManifest,
    saved: &catalog::SavedField<'_>,
    read: &mut impl FnMut(Digest) -> Result<Option<Vec<u8>>, String>,
) -> Result<RecoveredFieldArtifact, AnalysisPublicationError> {
    let (entry, field) = (saved.entry, saved.payload);
    let payload = super::super::field_reader::read_field_payload(field, read)?;
    let values = decode_field_values(&payload)?;
    let recovered = RecoveredField::new(
        entry.definition.clone(),
        entry.sample,
        AnalysisField::host_f64(
            &field.field_id,
            // The staged field keeps the published state (ordinal) its producer stored.
            entry
                .definition
                .layout()
                .with_ordinal(field.template.layout.ordinal),
            field.shape.clone(),
            values,
        ),
    )
    .map_err(|e| e.to_string())?;
    if recovered.identity() != entry.field {
        return Err("original field differs from authenticated source catalog".into());
    }
    RecoveredFieldArtifact::new(
        catalog.recovery_request,
        catalog.source,
        catalog.topology_digest,
        catalog.entity_counts,
        vec![recovered],
    )
    .map_err(|e| e.to_string().into())
}

impl InMemoryAnalysisArtifactStore {
    pub(in crate::analysis::storage) fn newest_startable_runs(
        &self,
        maximum_runs: usize,
    ) -> Result<StartableRuns, AnalysisPublicationError> {
        let runs = self
            .runs
            .read()
            .map_err(|_| "field source store poisoned")?;
        let mut newest = catalog::StartableRunsBuilder::new(maximum_runs);
        for record in runs.values() {
            newest.add(record)?;
        }
        Ok(newest.finish())
    }

    pub(in crate::analysis::storage) fn startable_fields(
        &self,
        run_id: &str,
        maximum: u64,
    ) -> Result<Option<Vec<String>>, AnalysisPublicationError> {
        validate_run_id_token(run_id)?;
        let runs = self
            .runs
            .read()
            .map_err(|_| "field source store poisoned")?;
        match runs.get(run_id) {
            None => Ok(None),
            Some(PersistedAnalysisArtifact::Standard(run)) => {
                publication::resident(run.as_ref(), maximum)?;
                validate_persisted_run(run, run_id)?;
                Ok(Some(catalog::startable(run)))
            }
            Some(_) => Ok(Some(Vec::new())),
        }
    }

    pub(in crate::analysis::storage) fn export_original_field(
        &self,
        run_id: &str,
        field_id: &str,
        maximum: u64,
    ) -> Result<Option<InitialFieldBinding>, AnalysisPublicationError> {
        validate_run_id_token(run_id)?;
        validate_field_id(field_id)?;
        let runs = self
            .runs
            .read()
            .map_err(|_| "field source store poisoned")?;
        let Some(PersistedAnalysisArtifact::Standard(run)) = runs.get(run_id) else {
            return Ok(None);
        };
        let metadata = publication::resident(run.as_ref(), maximum)?;
        let remaining = maximum.checked_sub(metadata).ok_or_else(|| {
            AnalysisPublicationError::ResourceLimit {
                message: "field source metadata exceeds read ceiling".into(),
            }
        })?;
        validate_persisted_run(run, run_id)?;
        let Some(source) = catalog::select(run, field_id)? else {
            return Ok(None);
        };
        source_workspace(&source, remaining)?;
        let chunks = self
            .chunks
            .read()
            .map_err(|_| "field source chunks poisoned")?;
        reconstruct(run_id, &source, |digest| {
            let Some(bytes) = chunks.get(&digest) else {
                return Ok(None);
            };
            if bytes.len() as u64 > remaining {
                return Err("original field chunk exceeds read ceiling".into());
            }
            Ok(Some(bytes.to_vec()))
        })
        .map(Some)
    }
}
impl access::FilesystemAccess<'_> {
    pub(in crate::analysis::storage) fn newest_startable_runs(
        &self,
        maximum_runs: usize,
    ) -> Result<StartableRuns, AnalysisPublicationError> {
        let mut newest = catalog::StartableRunsBuilder::new(maximum_runs);
        let unread = self.visit_persisted_runs(|record| newest.add(&record))?;
        newest.add_unread(unread.len());
        Ok(newest.finish())
    }

    pub(in crate::analysis::storage) fn startable_fields(
        &self,
        run_id: &str,
        maximum: u64,
    ) -> Result<Option<Vec<String>>, AnalysisPublicationError> {
        self.with_source_record(run_id, maximum, |record| match record {
            PersistedAnalysisArtifact::Standard(run) => Ok(catalog::startable(run)),
            _ => Ok(Vec::new()),
        })
    }

    pub(in crate::analysis::storage) fn export_original_field(
        &self,
        run_id: &str,
        field_id: &str,
        maximum: u64,
    ) -> Result<Option<InitialFieldBinding>, AnalysisPublicationError> {
        validate_field_id(field_id)?;
        let field = self.with_source_record(run_id, maximum, |record| {
            let PersistedAnalysisArtifact::Standard(run) = record else {
                return Ok(None);
            };
            let Some(source) = catalog::select(run, field_id)? else {
                return Ok(None);
            };
            let _construction =
                self.reserve_resident(source_workspace(&source, self.remaining_bytes())?)?;
            reconstruct(run_id, &source, |digest| {
                self.read_chunk(digest).map_err(|e| e.to_string())
            })
            .map(Some)
        })?;
        Ok(field.flatten())
    }

    /// Reads one saved run, checked against its publication; `None` when there is no such run.
    fn with_source_record<T>(
        &self,
        run_id: &str,
        maximum: u64,
        read: impl FnOnce(&PersistedAnalysisArtifact) -> Result<T, AnalysisPublicationError>,
    ) -> Result<Option<T>, AnalysisPublicationError> {
        let Some((path, expected, remaining)) = self.assessment_record_path(run_id, maximum)?
        else {
            return Ok(None);
        };
        let Some(bytes) = self.read_bounded_artifact(&path, remaining)? else {
            return Ok(None);
        };
        let metadata = self.admit_json_metadata(&bytes)?;
        let _retained = self.reserve_resident(metadata)?;
        let record = decode_persisted_artifact(&bytes, run_id)?;
        record.admit(run_id, ResultUse::Continue)?;
        if let Some(expected) = expected {
            if publication::record_digest(&record)? != expected {
                return Err("field source differs from committed publication".into());
            }
        }
        read(&record).map(Some)
    }
}
