//! Exact local cursor for one ParquetDatastore handle. It owns no runtime,
//! stream, Arrow buffers or filesystem capability between method calls.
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
}

#[derive(Debug, Default)]
struct State {
    source: Option<Arc<ParquetDatastoreSource>>,
    position: ParquetDatastorePosition,
    in_flight: bool,
}

#[derive(Debug)]
pub struct ParquetDatastoreCursor {
    session: Option<Weak<()>>,
    state: Mutex<State>,
}

impl PartialEq for ParquetDatastoreCursor {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParquetDatastoreCursorError {
    ForeignSession,
    InFlight,
    Retired,
    ChangedSource,
    InvalidAdvance,
}

impl ParquetDatastoreCursor {
    pub fn new(session: Option<Weak<()>>) -> Self {
        Self {
            session,
            state: Mutex::new(State::default()),
        }
    }

    /// Lease the one committed position without holding a lock across I/O.
    /// Dropping the transaction releases exclusivity and leaves state intact.
    pub fn begin(
        &self,
        session: &Weak<()>,
    ) -> Result<ParquetDatastoreTransaction<'_>, ParquetDatastoreCursorError> {
        use ParquetDatastoreCursorError::*;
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
        Ok(ParquetDatastoreTransaction {
            owner: self,
            position: state.position,
            source: state.source.clone(),
        })
    }
}

pub struct ParquetDatastoreTransaction<'a> {
    owner: &'a ParquetDatastoreCursor,
    position: ParquetDatastorePosition,
    source: Option<Arc<ParquetDatastoreSource>>,
}

impl ParquetDatastoreTransaction<'_> {
    pub fn source(&self) -> Option<&Arc<ParquetDatastoreSource>> {
        self.source.as_ref()
    }

    pub fn position(&self) -> ParquetDatastorePosition {
        self.position
    }

    /// Bind the original immutable input after a successful observation.
    pub fn observe(
        self,
        source: Arc<ParquetDatastoreSource>,
    ) -> Result<(), ParquetDatastoreCursorError> {
        self.publish(source, self.position)
    }

    pub fn reset(
        self,
        source: Arc<ParquetDatastoreSource>,
    ) -> Result<(), ParquetDatastoreCursorError> {
        self.publish(source, ParquetDatastorePosition::default())
    }

    pub fn advance(
        self,
        source: Arc<ParquetDatastoreSource>,
        position: ParquetDatastorePosition,
    ) -> Result<(), ParquetDatastoreCursorError> {
        if position <= self.position {
            return Err(ParquetDatastoreCursorError::InvalidAdvance);
        }
        self.publish(source, position)
    }

    fn publish(
        &self,
        source: Arc<ParquetDatastoreSource>,
        position: ParquetDatastorePosition,
    ) -> Result<(), ParquetDatastoreCursorError> {
        use ParquetDatastoreCursorError::*;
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

impl Drop for ParquetDatastoreTransaction<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.owner.state.lock() {
            state.in_flight = false;
        }
    }
}
