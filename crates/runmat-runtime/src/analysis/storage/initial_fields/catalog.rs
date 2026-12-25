use super::*;
pub(in crate::analysis::storage) fn validate_catalog(
    run: &PersistedRunArtifact,
) -> Result<(), String> {
    let Some(catalog) = &run.original_fields else {
        return Ok(());
    };
    catalog.validate().map_err(|e| e.to_string())?;
    for entry in &catalog.fields {
        let fields = run
            .fields
            .iter()
            .filter(|f| f.field_id == entry.definition.field_id())
            .collect::<Vec<_>>();
        let [field] = fields.as_slice() else {
            return Err("original field has no unique persisted payload".into());
        };
        let count = entry.definition.stored_entities(catalog.entity_counts);
        if field.shape
            != entry
                .definition
                .storage_shape(count)
                .map_err(|e| e.to_string())?
        {
            return Err("original field catalog differs from stored shape".into());
        }
    }
    Ok(())
}

pub(super) struct OriginalFieldSource<'a> {
    pub catalog: &'a RecoveredFieldArtifactManifest,
    pub field: SavedField<'a>,
    /// The temperature on the second side of the run's joints at the same sample.
    pub second_side: Option<SavedField<'a>>,
}

pub(super) struct SavedField<'a> {
    pub entry: &'a RecoveredFieldArtifactEntry,
    pub payload: &'a PersistedFieldArtifact,
}

impl<'a> SavedField<'a> {
    fn of(
        run: &'a PersistedRunArtifact,
        entry: &'a RecoveredFieldArtifactEntry,
    ) -> Result<Self, AnalysisPublicationError> {
        let payload = run
            .fields
            .iter()
            .find(|field| field.field_id == entry.definition.field_id())
            .ok_or("original field payload missing")?;
        Ok(Self { entry, payload })
    }
}

pub(super) fn select<'a>(
    run: &'a PersistedRunArtifact,
    field_id: &str,
) -> Result<Option<OriginalFieldSource<'a>>, AnalysisPublicationError> {
    let Some(catalog) = &run.original_fields else {
        return Ok(None);
    };
    let mut selected = catalog
        .fields
        .iter()
        .filter(|e| e.definition.field_id() == field_id);
    let Some(entry) = selected.next() else {
        return Ok(None);
    };
    if selected.next().is_some() {
        return Err("initial field requires an explicit unique source sample".into());
    }
    let mut sides = catalog.fields.iter().filter(|side| {
        side.sample == entry.sample && is_second_side_of(&side.definition, &entry.definition)
    });
    let second_side = sides
        .next()
        .map(|side| SavedField::of(run, side))
        .transpose()?;
    if sides.next().is_some() {
        return Err("saved temperature has several second sides".into());
    }
    Ok(Some(OriginalFieldSource {
        catalog,
        field: SavedField::of(run, entry)?,
        second_side,
    }))
}

/// Saved fields a start can read, by id: one id per saved sample, in sample order.
pub(super) fn startable(run: &PersistedRunArtifact) -> Vec<String> {
    let fields = run.original_fields.iter().flat_map(|c| &c.fields);
    let mut ids = fields
        .filter(|entry| can_start_a_study(&entry.definition))
        .map(|entry| entry.definition.field_id().to_owned())
        .collect::<Vec<_>>();
    ids.sort_by_cached_key(|id| {
        let (name, sample) = split_sample(id);
        (name.to_owned(), sample)
    });
    // An id with several samples can't be named by a study.
    let mut unique = Vec::<String>::new();
    for samples in ids.chunk_by(|a, b| a == b) {
        if let [id] = samples {
            unique.push(id.clone());
        }
    }
    unique
}

/// `thermal.temperature.12` is sample 12 of `thermal.temperature`.
pub(super) fn split_sample(id: &str) -> (&str, Option<u64>) {
    match id.rsplit_once('.') {
        Some((name, sample)) if sample.parse::<u64>().is_ok() => (name, sample.parse().ok()),
        _ => (id, None),
    }
}

/// Saved runs a start can name, newest first.
#[derive(Debug, Default, PartialEq)]
pub struct StartableRuns {
    pub run_ids: Vec<String>,
    /// Every saved run, with or without a field that can start a study.
    pub saved: usize,
}

pub(super) struct StartableRunsBuilder {
    maximum: usize,
    saved: usize,
    newest: Vec<(DateTime<Utc>, String)>,
}

impl StartableRunsBuilder {
    pub(super) fn new(maximum: usize) -> Self {
        Self {
            maximum,
            saved: 0,
            newest: Vec::new(),
        }
    }

    pub(super) fn add(
        &mut self,
        record: &PersistedAnalysisArtifact,
    ) -> Result<(), AnalysisPublicationError> {
        self.saved += 1;
        let PersistedAnalysisArtifact::Standard(run) = record else {
            return Ok(());
        };
        if startable(run).is_empty() {
            return Ok(());
        }
        let created = DateTime::parse_from_rfc3339(&run.created_at)
            .map_err(|error| format!("saved run has an invalid creation time: {error}"))?;
        self.newest
            .push((created.to_utc(), run.metadata.run_id.clone()));
        self.newest.sort_by(|a, b| b.cmp(a));
        self.newest.truncate(self.maximum);
        Ok(())
    }

    /// Studies saved by another version of RunMat: there, but not readable.
    pub(super) fn add_unread(&mut self, studies: usize) {
        self.saved += studies;
    }

    pub(super) fn finish(self) -> StartableRuns {
        StartableRuns {
            run_ids: self.newest.into_iter().map(|(_, id)| id).collect(),
            saved: self.saved,
        }
    }
}
