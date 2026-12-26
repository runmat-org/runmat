//! Scoped artifact record reads and bounded authenticated metadata caching.
use super::*;
use crate::analysis::storage::publication::CommittedRecord;

impl FilesystemAccess<'_> {
    pub(in crate::analysis::storage) fn decode_record(
        &self,
        bytes: &[u8],
        run_id: &str,
    ) -> Result<PersistedAnalysisArtifact, AnalysisPublicationError> {
        self.admit_run_record(bytes)?;
        decode_persisted_artifact(bytes, run_id).map_err(Into::into)
    }

    /// Refuse a run record whose decoding would pass the memory this process may use.
    fn admit_run_record(&self, bytes: &[u8]) -> Result<(), AnalysisPublicationError> {
        crate::analysis::storage::assessment::SavedContent::RunRecord
            .resident_bytes(bytes, self.remaining_bytes())
            .map(|_| ())
            .map_err(AnalysisPublicationError::from)
    }

    pub(in crate::analysis::storage) fn admit_json_metadata(
        &self,
        bytes: &[u8],
    ) -> Result<u64, AnalysisPublicationError> {
        runmat_canonical_codec::json_materialization_resident_bytes_estimate(
            bytes,
            runmat_canonical_codec::CanonicalLimits::content_bounded(
                usize::try_from(self.remaining_bytes()).map_err(|_| {
                    AnalysisPublicationError::ResourceLimit {
                        message: "artifact budget exceeds address space".into(),
                    }
                })?,
                65_536,
                64,
            ),
            self.remaining_bytes(),
        )
        .map_err(AnalysisPublicationError::from)
    }

    pub(in crate::analysis::storage) fn decode_metadata<T: serde::de::DeserializeOwned>(
        &self,
        bytes: &[u8],
    ) -> Result<T, AnalysisPublicationError> {
        self.admit_json_metadata(bytes)?;
        serde_json::from_slice(bytes).map_err(AnalysisPublicationError::from)
    }

    pub(in crate::analysis::storage) fn ensure_runs_directory(
        &self,
    ) -> Result<(), AnalysisPublicationError> {
        self.ensure_owned_directory(&self.root, "analysis artifact root")?;
        let runs = self.root.join("runs");
        self.ensure_owned_directory(&runs, "analysis artifact runs directory")?;
        Ok(())
    }

    pub(in crate::analysis::storage) fn ensure_objects_directory(
        &self,
    ) -> Result<(), AnalysisPublicationError> {
        self.ensure_owned_directory(
            &self.objects_directory(),
            "analysis artifact objects directory",
        )
    }

    pub(in crate::analysis::storage) fn read_chunk(
        &self,
        digest: Digest,
    ) -> Result<Option<Vec<u8>>, AnalysisPublicationError> {
        let path = self.object_path(digest);
        match self.fs_symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type() == FsFileType::File => {}
            Ok(metadata) => {
                return Err(format!(
                    "analysis field chunk must be a regular file, found {:?}",
                    metadata.file_type()
                )
                .into());
            }
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(format!("failed to inspect analysis field chunk: {error}").into())
            }
        }
        let bytes = self.fs_read(path).map_err(|error| {
            AnalysisPublicationError::from_io(error).context("failed to read field chunk")
        })?;
        if Digest::sha256(&bytes) != digest {
            return Err("analysis field chunk differs from its content address"
                .to_string()
                .into());
        }
        Ok(Some(bytes))
    }

    pub(in crate::analysis::storage) fn read_standard(
        &self,
        run_id: &str,
    ) -> Result<Option<Arc<PersistedRunArtifact>>, AnalysisPublicationError> {
        Ok(match self.read_record(run_id)? {
            Some(StoredRecord::Standard(run)) => Some(run),
            _ => None,
        })
    }

    /// The decoded record of `run_id`, checked in full against its publication. A record a
    /// publication binds is kept decoded under that publication's digest.
    ///
    /// A kept frequency record is used again only while its file has the checksum it was decoded
    /// from: file times are too coarse to tell a change, and some stores have none. Reads inside
    /// one [`with_result_reads`] see one state of the store and share one checksum.
    pub(in crate::analysis::storage) fn read_record(
        &self,
        run_id: &str,
    ) -> Result<Option<StoredRecord>, AnalysisPublicationError> {
        validate_run_id_token(run_id)?;
        let Some((path, expected)) = self.publication_record_path(run_id)? else {
            return Ok(None);
        };
        let kept = if let Some(expected) = expected {
            let cache = self
                .manifests
                .read()
                .map_err(|_| "analysis manifest cache lock poisoned")?;
            let bound = cache.identities.get(run_id) == Some(&expected);
            cache.entries.get(run_id).filter(|_| bound).cloned()
        } else {
            None
        };
        if let Some(kept) = &kept {
            if kept.file.is_none() || kept.file == async_access::file_seen(&path) {
                return Ok(Some(kept.record.clone()));
            }
        }
        match self.fs_symlink_metadata(&path) {
            Ok(metadata) if metadata.file_type() == FsFileType::File => {}
            Ok(metadata) => {
                return Err(format!(
                    "analysis run artifact must be a regular file, found {:?}",
                    metadata.file_type()
                )
                .into());
            }
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(format!("failed to inspect run artifact: {error}").into()),
        }
        let bytes = self.fs_read(&path).map_err(|error| {
            AnalysisPublicationError::from_io(error).context("failed to read run artifact")
        })?;
        if let Some(kept) = kept {
            let file = Digest::sha256(&bytes);
            if kept.file == Some(file) {
                async_access::note_file(&path, file);
                return Ok(Some(kept.record));
            }
        }
        let record = StoredRecord::from(self.decode_bound_record(&bytes, run_id)?);
        let file = match &record {
            StoredRecord::Standard(_) => None,
            _ => Some(Digest::sha256(&bytes)),
        };
        if let Some(file) = file {
            async_access::note_file(&path, file);
        }
        let mut cache = self
            .manifests
            .write()
            .map_err(|_| "analysis manifest cache lock poisoned")?;
        cache.entries.remove(run_id);
        cache.order.retain(|id| id != run_id);
        if cache.entries.len() == 8 {
            if let Some(oldest) = cache.order.pop_front() {
                cache.entries.remove(&oldest);
                cache.identities.remove(&oldest);
            }
        }
        cache.order.push_back(run_id.into());
        let kept = KeptRecord {
            record: record.clone(),
            file,
        };
        cache.entries.insert(run_id.into(), kept);
        if let Some(digest) = expected {
            cache.identities.insert(run_id.into(), digest);
        } else {
            cache.identities.remove(run_id);
        }
        Ok(Some(record))
    }

    /// Visits every record in the current format, for retention. Returns the study publications
    /// left out because they hold a record in another format.
    pub(in crate::analysis::storage) fn visit_persisted_runs(
        &self,
        mut visit: impl FnMut(PersistedAnalysisArtifact) -> Result<(), AnalysisPublicationError>,
    ) -> Result<std::collections::BTreeSet<Digest>, AnalysisPublicationError> {
        discovery::visit_supported_artifacts_admitted(
            self,
            |bytes| self.reserve_resident(self.admit_json_metadata(bytes)?),
            decode_current_artifact,
            &mut visit,
        )?;
        self.visit_publication_records(visit)
    }

    /// Visits every stored result this runtime opens, whatever format it has, and reports each
    /// one in another format that it cannot open.
    pub(in crate::analysis::storage) fn visit_stored_results(
        &self,
        mut visit: impl FnMut(PersistedAnalysisArtifact) -> Result<(), AnalysisPublicationError>,
        mut report: impl FnMut(UnreadableResult),
    ) -> Result<(), AnalysisPublicationError> {
        discovery::visit_supported_artifacts_admitted(
            self,
            |bytes| self.reserve_resident(self.admit_json_metadata(bytes)?),
            |bytes, id| {
                decode_persisted_artifact(bytes, id)
                    .map(Ok)
                    .or_else(|error| UnreadableResult::of(id, bytes, error).map(Err))
            },
            |record| match record {
                Ok(record) => visit(record),
                Err(result) => {
                    report(result);
                    Ok(())
                }
            },
        )?;
        self.visit_committed_records(|_, id, record| match record {
            CommittedRecord::Current(record) => visit(*record),
            CommittedRecord::OtherFormat { bytes, expected } => {
                let opened = decode_persisted_artifact(&bytes, id).and_then(|record| {
                    if publication::record_digest(&record)? == expected {
                        Ok(record)
                    } else {
                        Err("run differs from its committed publication".into())
                    }
                });
                match opened {
                    Ok(record) => visit(record),
                    Err(error) => {
                        report(
                            UnreadableResult::of(id, &bytes, error)
                                .map_err(AnalysisPublicationError::from)?,
                        );
                        Ok(())
                    }
                }
            }
        })
    }
}
