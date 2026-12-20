//! Session-owned datastore cursor. It retains no runtime, stream, Arrow
//! buffers or filesystem capability between method calls.
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, Weak},
};

/// Position in the original immutable inventory and physical row groups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ParquetDatastorePosition {
    pub file: usize,
    pub row_group: usize,
    pub row: usize,
}

/// Immutable resolved paths retain their original working-directory meaning.
/// Only an unrestricted local method may allocate and prepare this inventory.
#[derive(Debug)]
pub struct ParquetDatastoreSource {
    pub generation: Weak<()>,
    pub authored_locations: Vec<String>,
    pub paths: Vec<PathBuf>,
    pub file_set: Option<Arc<FileSetSource>>,
}

/// Metadata for one ordinary (non-blocked) immutable inventory file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarFileInfo {
    pub filename: PathBuf,
    pub file_size: u64,
}

#[derive(Debug)]
pub struct FileSetSource {
    pub generation: Weak<()>,
    pub files: Vec<SelectedFileSetEntry>,
}

/// Retained inventory evidence, not an I/O capability. The revision is
/// available to the native owner but is never a FileInfo property.
pub struct SelectedFileSetEntry {
    pub info: ScalarFileInfo,
    pub revision: String,
}

impl std::fmt::Debug for SelectedFileSetEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SelectedFileSetEntry")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

/// The selected file roots stay fixed across reads and resets. In-memory
/// arrays do not require a filesystem generation or locations.
#[derive(Debug, Default)]
pub struct ObservationSource {
    pub generation: Weak<()>,
    pub locations: Vec<super::DeferredFileDatastoreLocation>,
}
/// Ordered by observation (file for file-backed sources), then row within that file.
pub type ObservationCursor = SelectedDatastoreCursor<ObservationSource, (usize, usize)>;
pub type FileSetCursor = SelectedDatastoreCursor<FileSetSource, usize>;
pub type ParquetDatastoreCursor =
    SelectedDatastoreCursor<ParquetDatastoreSource, ParquetDatastorePosition>;
pub type ParquetDatastoreTransaction<'a> =
    SelectedDatastoreTransaction<'a, ParquetDatastoreSource, ParquetDatastorePosition>;
pub use DatastoreCursorError as ParquetDatastoreCursorError;

impl SelectedDatastoreCursor<ParquetDatastoreSource, ParquetDatastorePosition> {
    /// The immutable inventory from a FileSet, independent of read position.
    pub fn file_set_inventory(&self) -> Result<Option<Arc<FileSetSource>>, DatastoreCursorError> {
        let state = self
            .state
            .lock()
            .map_err(|_| DatastoreCursorError::Retired)?;
        Ok(state
            .source
            .as_ref()
            .and_then(|source| source.file_set.clone()))
    }
}

#[derive(Debug)]
struct State<S, P> {
    source: Option<Arc<S>>,
    position: P,
    in_flight: bool,
}

#[derive(Debug)]
pub struct SelectedDatastoreCursor<S, P> {
    session: Option<Weak<()>>,
    supplied_inventory: bool,
    state: Mutex<State<S, P>>,
}

impl<S, P> PartialEq for SelectedDatastoreCursor<S, P> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatastoreCursorError {
    ForeignSession,
    InFlight,
    Retired,
    ChangedSource,
    InvalidAdvance,
}

impl<S, P: Copy + Default + Ord> SelectedDatastoreCursor<S, P> {
    pub fn new(session: Option<Weak<()>>) -> Self {
        Self::with_source(session, None)
    }

    pub fn bound(session: Weak<()>, source: Arc<S>) -> Self {
        Self::with_source(Some(session), Some(source))
    }

    pub fn has_session_owner(&self) -> bool {
        self.session.is_some()
    }

    /// This cursor was issued over a fully resolved file inventory, rather
    /// than an authored file/folder search that still needs its filters.
    pub fn has_supplied_inventory(&self) -> bool {
        self.supplied_inventory
    }

    fn with_source(session: Option<Weak<()>>, source: Option<Arc<S>>) -> Self {
        Self {
            session,
            supplied_inventory: source.is_some(),
            state: Mutex::new(State {
                source,
                position: P::default(),
                in_flight: false,
            }),
        }
    }

    /// Lease the one committed position without holding a lock across I/O.
    /// Dropping the transaction releases exclusivity and leaves state intact.
    pub fn begin(
        &self,
        session: &Weak<()>,
    ) -> Result<SelectedDatastoreTransaction<'_, S, P>, DatastoreCursorError> {
        use DatastoreCursorError::*;
        if !self
            .session
            .as_ref()
            .is_some_and(|owner| owner.ptr_eq(session) && owner.strong_count() != 0)
        {
            return Err(ForeignSession);
        }
        let mut state = self.state.lock().map_err(|_| Retired)?;
        if state.in_flight {
            return Err(InFlight);
        }
        state.in_flight = true;
        Ok(SelectedDatastoreTransaction {
            owner: self,
            position: state.position,
            source: state.source.clone(),
        })
    }
}

pub struct SelectedDatastoreTransaction<'a, S, P> {
    owner: &'a SelectedDatastoreCursor<S, P>,
    position: P,
    source: Option<Arc<S>>,
}

impl<S, P: Copy + Default + Ord> SelectedDatastoreTransaction<'_, S, P> {
    pub fn source(&self) -> Option<&Arc<S>> {
        self.source.as_ref()
    }

    pub fn position(&self) -> P {
        self.position
    }

    /// Bind the original immutable input after a successful observation.
    pub fn observe(self, source: Arc<S>) -> Result<(), DatastoreCursorError> {
        self.publish(source, self.position)
    }

    pub fn reset(self, source: Arc<S>) -> Result<(), DatastoreCursorError> {
        self.publish(source, P::default())
    }

    pub fn advance(self, source: Arc<S>, position: P) -> Result<(), DatastoreCursorError> {
        if position <= self.position {
            return Err(DatastoreCursorError::InvalidAdvance);
        }
        self.publish(source, position)
    }

    fn publish(&self, source: Arc<S>, position: P) -> Result<(), DatastoreCursorError> {
        use DatastoreCursorError::*;
        if self
            .source
            .as_ref()
            .is_some_and(|selected| !Arc::ptr_eq(selected, &source))
        {
            return Err(ChangedSource);
        }
        let mut state = self.owner.state.lock().map_err(|_| Retired)?;
        state.source = Some(source);
        state.position = position;
        Ok(())
    }
}

impl<S, P> Drop for SelectedDatastoreTransaction<'_, S, P> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.owner.state.lock() {
            state.in_flight = false;
        }
    }
}
