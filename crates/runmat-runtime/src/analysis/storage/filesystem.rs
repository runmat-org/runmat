//! Filesystem artifact backend, including exact frequency publication storage.
use super::*;

impl access::FilesystemAccess<'_> {
    pub(in crate::analysis::storage) fn commit_publication(
        &self,
        publication: PreparedAnalysisPublication,
    ) -> Result<AnalysisPublicationReceipt, AnalysisPublicationError> {
        publication::filesystem::commit(self, publication)
    }
    pub(in crate::analysis::storage) fn load_publication(
        &self,
        identity: Digest,
        maximum_bytes: u64,
    ) -> Result<Option<serde_json::Value>, AnalysisPublicationError> {
        publication::filesystem::load(self, identity, maximum_bytes)
    }

    pub(in crate::analysis::storage) fn load_publication_manifest_path(
        &self,
        path: &Path,
        maximum_bytes: u64,
    ) -> Result<serde_json::Value, AssessmentStoreError> {
        let directory = path
            .parent()
            .and_then(|parent| parent.file_name())
            .and_then(|name| name.to_str())
            .ok_or_else(|| AssessmentStoreError::Invalid("publication path is malformed".into()))?;
        let identity = format!("sha256:{directory}")
            .parse::<Digest>()
            .map_err(|e| AssessmentStoreError::Invalid(e.to_string()))?;
        if path != publication::filesystem::directory(self, identity).join("manifest.json") {
            return Err(AssessmentStoreError::Invalid(
                "publication path is outside its original store".into(),
            ));
        }
        publication::filesystem::load_bounded(self, identity, maximum_bytes)?
            .ok_or_else(|| AssessmentStoreError::Invalid("publication is not committed".into()))
    }
    pub(in crate::analysis::storage) fn load_observation_publication(
        &self,
        run_id: &str,
    ) -> Result<Option<crate::analysis::ThermalObservationPublication>, AnalysisPublicationError>
    {
        self.observation_publication(run_id)
    }

    pub(in crate::analysis::storage) fn load_observation_history_sample(
        &self,
        run_id: &str,
        observation_id: &runmat_analysis_core::ObservationId,
        sample: runmat_analysis_fea::results::field::RecoveredFieldSample,
    ) -> Result<ObservationHistoryLookup, AnalysisPublicationError> {
        self.observation_sample(run_id, observation_id, sample)
    }
    pub(in crate::analysis::storage) fn persist_prepared_run(
        &self,
        run: &AnalysisRunResult,
        prepared: PreparedRunArtifact,
    ) -> Result<AnalysisArtifactRecord, AnalysisPublicationError> {
        validate_run_identity(run)?;
        self.reserve_standalone(&run.run_id)?;
        let path = self.run_path(&run.run_id)?;
        self.ensure_runs_directory()?;
        self.ensure_objects_directory()?;

        publication::filesystem::reclamation::before_standalone(
            self,
            &prepared.persisted.metadata.run_id,
            &prepared.persisted.metadata.run.identity,
            &prepared.persisted.created_at,
            prepared.chunks.keys().copied(),
        )?;

        for (digest, chunk) in &prepared.chunks {
            match self
                .atomic_create_new(self.object_path(*digest), chunk)
                .map_err(|error| {
                    AnalysisPublicationError::from_io(error)
                        .context("failed to publish immutable field chunk")
                })? {
                AtomicCreateResult::Published { .. } => {}
                AtomicCreateResult::Existing(existing) if existing == *chunk => {}
                AtomicCreateResult::Existing(_) => {
                    return Err("analysis field chunk digest collision".to_string().into());
                }
            }
        }
        let bytes = serde_json::to_vec_pretty(&prepared.persisted)
            .map_err(|err| format!("failed to encode run artifact: {err}"))?;
        crate::analysis::fea_run_admission::FeaRunScope::check_publication_checked()
            .map_err(|denied| AnalysisPublicationError::from(denied.to_string()))?;
        match self.atomic_create_new(&path, &bytes).map_err(|error| {
            AnalysisPublicationError::from_io(error)
                .context("failed to publish immutable run artifact")
        })? {
            AtomicCreateResult::Published { .. } => {}
            AtomicCreateResult::Existing(existing_bytes) => {
                let PersistedAnalysisArtifact::Standard(existing) =
                    self.decode_record(&existing_bytes, &run.run_id)?
                else {
                    return Err("analysis run identity already contains another result kind".into());
                };
                if !same_persisted_content(&existing, &prepared.persisted) {
                    return Err("analysis run identity already contains different content".into());
                }
                return artifact_record(run, existing.created_at).map_err(Into::into);
            }
        }
        prune_filesystem_runs(self, &run.run_id)?;
        // Retention may have removed a run whose immutable manifest is cached.
        // A later lookup must observe the filesystem rather than resurrecting it.
        *self
            .manifests
            .write()
            .map_err(|_| "analysis manifest cache lock poisoned")? =
            FilesystemManifestCache::default();

        artifact_record(run, prepared.persisted.created_at).map_err(Into::into)
    }

    pub(in crate::analysis::storage) fn load_run(
        &self,
        run_id: &str,
    ) -> Result<Option<AnalysisRunResult>, AnalysisPublicationError> {
        let Some(persisted) = self.read_standard(run_id)? else {
            return Ok(None);
        };
        Ok(Some(materialize_run(&persisted, |digest| {
            self.read_chunk(digest).map_err(|e| e.to_string())
        })?))
    }

    pub(in crate::analysis::storage) fn load_run_metadata(
        &self,
        run_id: &str,
    ) -> Result<Option<AnalysisRunResult>, AnalysisPublicationError> {
        Ok(self.read_standard(run_id)?.map(|run| run.metadata.clone()))
    }

    pub(in crate::analysis::storage) fn load_assessment_metadata(
        &self,
        run_id: &str,
        maximum_bytes: u64,
    ) -> Result<Option<AssessmentRunEvidence>, AssessmentStoreError> {
        let Some((path, expected, remaining)) =
            self.assessment_record_path(run_id, maximum_bytes)?
        else {
            return Ok(None);
        };
        let Some((record, record_bytes)) = assessment::read_saved_file(
            self,
            SavedContent::RunRecord,
            &path,
            remaining,
            |bytes| self.decode_record(bytes, run_id),
        )?
        else {
            return Ok(None);
        };
        record
            .admit(run_id, ResultUse::Assess)
            .map_err(AssessmentStoreError::Invalid)?;
        if let Some(expected) = expected {
            if publication::record_digest(&record).map_err(AssessmentStoreError::Invalid)?
                != expected
            {
                return Err(AssessmentStoreError::Invalid(
                    "run differs from its committed publication".into(),
                ));
            }
        }
        match record {
            PersistedAnalysisArtifact::Standard(run) => {
                Ok(Some(AssessmentRunEvidence::from(&run.metadata)))
            }
            PersistedAnalysisArtifact::StructuralFrequency(run) => frequency::assessment_evidence(
                &run,
                remaining - record_bytes,
                self.remaining_bytes(),
                |digest, limit| self.read_bounded_artifact(&self.object_path(digest), limit),
            )
            .map(Some),
            PersistedAnalysisArtifact::AcousticFrequency(run) => {
                frequency_sample::assessment_evidence(&run, self.remaining_bytes()).map(Some)
            }
        }
    }

    pub(in crate::analysis::storage) fn load_field_inventory(
        &self,
        run_id: &str,
    ) -> Result<Option<Vec<AnalysisField>>, AnalysisPublicationError> {
        Ok(self
            .read_standard(run_id)?
            .map(|run| persisted_field_inventory(&run)))
    }

    /// The render tiles a run saved: a standard run's, or a structural or acoustic frequency
    /// sweep's.
    pub(in crate::analysis::storage) fn load_render_tile_index(
        &self,
        run_id: &str,
    ) -> Result<Option<RenderTileIndex>, AnalysisPublicationError> {
        Ok(match self.read_record(run_id)? {
            None => None,
            Some(StoredRecord::Standard(run)) => run.render_tiles.clone(),
            Some(StoredRecord::StructuralFrequency(run)) => run.render_tiles.clone(),
            Some(StoredRecord::AcousticFrequency(run)) => run.render_tiles.clone(),
        })
    }

    pub(in crate::analysis::storage) fn plan_render_view(
        &self,
        run_id: &str,
        view: Option<RenderViewRequest>,
    ) -> Result<Option<RenderViewSelection>, AnalysisPublicationError> {
        self.load_render_tile_index(run_id)?
            .map(|index| index.select_view_validated(view))
            .transpose()
            .map_err(Into::into)
    }

    pub(in crate::analysis::storage) fn load_render_tile(
        &self,
        run_id: &str,
        mesh_index: usize,
        tile_index: usize,
    ) -> Result<Option<RenderTile>, AnalysisPublicationError> {
        let Some(index) = self.load_render_tile_index(run_id)? else {
            return Ok(None);
        };
        let Some(descriptor) = index
            .meshes
            .get(mesh_index)
            .and_then(|mesh| mesh.tiles.get(tile_index))
        else {
            return Ok(None);
        };
        let bytes = self
            .read_chunk(descriptor.digest)?
            .ok_or("render tile object is missing")?;
        render_tiles::decode_tile(descriptor, &bytes)
            .map(Some)
            .map_err(Into::into)
    }

    pub(in crate::analysis::storage) fn load_render_lod_node(
        &self,
        run_id: &str,
        mesh_index: usize,
        node_index: usize,
    ) -> Result<Option<RenderTile>, AnalysisPublicationError> {
        let Some(index) = self.load_render_tile_index(run_id)? else {
            return Ok(None);
        };
        let Some(descriptor) = index
            .meshes
            .get(mesh_index)
            .and_then(|mesh| mesh.lod_nodes.get(node_index))
            .map(|node| &node.tile)
        else {
            return Ok(None);
        };
        let bytes = self
            .read_chunk(descriptor.digest)?
            .ok_or("render LOD object is missing")?;
        render_tiles::decode_tile(descriptor, &bytes)
            .map(Some)
            .map_err(Into::into)
    }

    pub(in crate::analysis::storage) fn load_render_topology(
        &self,
        run_id: &str,
    ) -> Result<Option<crate::analysis::AnalysisRenderTopology>, AnalysisPublicationError> {
        let Some(index) = self.load_render_tile_index(run_id)? else {
            return Ok(None);
        };
        render_tiles::reconstruct(&index, |digest| {
            self.read_chunk(digest).map_err(|e| e.to_string())
        })
        .map(Some)
        .map_err(Into::into)
    }

    pub(in crate::analysis::storage) fn load_field_values(
        &self,
        run_id: &str,
        selection: &AnalysisFieldSelection,
        options: AnalysisFieldRequestOptions,
    ) -> Result<AnalysisFieldPageLookup, AnalysisPublicationError> {
        let read = |digest| self.read_chunk(digest).map_err(|e| e.to_string());
        match self.read_record(run_id)? {
            None => Ok(AnalysisFieldPageLookup::RunNotFound),
            Some(StoredRecord::Standard(run)) => {
                field_page_from_artifact(&run, selection, options, read)
            }
            Some(StoredRecord::StructuralFrequency(run)) => {
                frequency::field_page(&run, selection, options, read)
            }
            Some(StoredRecord::AcousticFrequency(run)) => {
                frequency_sample::field_page(&run, selection, options, read)
            }
        }
        .map_err(Into::into)
    }

    pub(in crate::analysis::storage) fn list_runs(
        &self,
    ) -> Result<Vec<AnalysisRunResult>, AnalysisPublicationError> {
        let mut runs = Vec::new();
        self.visit_stored_results(
            |record| {
                if let PersistedAnalysisArtifact::Standard(persisted) = record {
                    runs.push(materialize_run(&persisted, |digest| {
                        self.read_chunk(digest).map_err(|e| e.to_string())
                    })?);
                }
                Ok(())
            },
            |_| {},
        )?;
        Ok(runs)
    }

    pub(in crate::analysis::storage) fn list_run_metadata(
        &self,
    ) -> Result<Vec<AnalysisRunResult>, AnalysisPublicationError> {
        Ok(self
            .list_stored_runs()?
            .runs
            .into_iter()
            .map(|(run, _)| run)
            .collect())
    }

    pub(in crate::analysis::storage) fn list_stored_runs(
        &self,
    ) -> Result<StoredRunList, AnalysisPublicationError> {
        let mut runs = Vec::new();
        let mut unreadable = Vec::new();
        self.visit_stored_results(
            |record| {
                let origin = record.origin();
                if let (PersistedAnalysisArtifact::Standard(persisted), Some(origin)) =
                    (record, origin)
                {
                    runs.push((persisted.metadata, origin));
                }
                Ok(())
            },
            |result| unreadable.push(result),
        )?;
        Ok(StoredRunList { runs, unreadable })
    }

    pub(in crate::analysis::storage) fn record_origin(
        &self,
        run_id: &str,
    ) -> Result<Option<ResultOrigin>, AnalysisPublicationError> {
        Ok(match self.read_record(run_id)? {
            None => None,
            Some(StoredRecord::Standard(run)) => {
                ResultOrigin::of(&run.schema_version, run.runmat_version.as_deref())
            }
            Some(StoredRecord::StructuralFrequency(run)) => {
                ResultOrigin::of(&run.schema_version, run.runmat_version.as_deref())
            }
            Some(StoredRecord::AcousticFrequency(run)) => {
                ResultOrigin::of(&run.schema_version, run.runmat_version.as_deref())
            }
        })
    }

    pub(in crate::analysis::storage) fn record_digest(
        &self,
        run_id: &str,
    ) -> Result<Option<Digest>, AnalysisPublicationError> {
        let Some((path, committed)) = self.publication_record_path(run_id)? else {
            return Ok(None);
        };
        // A committed publication names the digest its record is checked against when it is read.
        if committed.is_some() {
            return Ok(committed);
        }
        match self.fs_read(&path) {
            Ok(bytes) => Ok(Some(Digest::sha256(bytes))),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => {
                Err(AnalysisPublicationError::from_io(error).context("failed to read run artifact"))
            }
        }
    }

    pub(in crate::analysis::storage) fn load_structural_frequency(
        &self,
        run_id: &str,
    ) -> Result<Option<AnalysisStudyStepRunData>, AnalysisPublicationError> {
        self.load_structural_frequency_record(run_id)
    }

    pub(in crate::analysis::storage) fn load_acoustic_frequency(
        &self,
        run_id: &str,
    ) -> Result<Option<AnalysisStudyStepRunData>, AnalysisPublicationError> {
        self.load_acoustic_frequency_record(run_id)
    }
}

mod frequency_io;
