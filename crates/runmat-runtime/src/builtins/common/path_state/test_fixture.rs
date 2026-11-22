use std::io::{Error, ErrorKind, Result};
use std::sync::{atomic::Ordering, Arc};

use super::{layers::UserAuthorityState, PathEntry, SearchPath};

pub(crate) struct TestPathFixtureSnapshot {
    owner: Arc<SearchPath>,
    generation: u64,
    user_revision: Option<u64>,
    authority: UserAuthorityState,
    pub(crate) entries: Vec<PathEntry>,
}

/// An installed test-only path change. Ordinary setup exceptions, teardown,
/// and cancellation all retire this same owner.
#[derive(Debug)]
pub(crate) struct TestPathFixtureScope {
    owner: Arc<SearchPath>,
    original: Option<Vec<PathEntry>>,
    user_revision: Option<u64>,
    authority: UserAuthorityState,
}

impl SearchPath {
    pub(crate) fn snapshot_for_test_fixture(self: &Arc<Self>) -> Result<TestPathFixtureSnapshot> {
        let state = self
            .paths
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        if state.user_authority == UserAuthorityState::Stale {
            return Err(changed());
        }
        Ok(TestPathFixtureSnapshot {
            owner: Arc::clone(self),
            generation: self.generation(),
            user_revision: state.user_revision,
            authority: state.user_authority,
            entries: state.current.clone(),
        })
    }

    pub(crate) fn install_test_fixture_path(
        self: &Arc<Self>,
        snapshot: TestPathFixtureSnapshot,
        replacement: Vec<PathEntry>,
    ) -> Result<TestPathFixtureScope> {
        let mut state = self
            .paths
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        if !Arc::ptr_eq(self, &snapshot.owner)
            || self.generation() != snapshot.generation
            || state.user_revision != snapshot.user_revision
            || state.user_authority != snapshot.authority
        {
            return Err(changed());
        }
        if state.current != replacement {
            let next = snapshot
                .generation
                .checked_add(1)
                .ok_or_else(|| Error::other(super::PathGenerationExhausted))?;
            self.generation
                .compare_exchange(
                    snapshot.generation,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .map_err(|_| changed())?;
            state.current = replacement;
        }
        Ok(TestPathFixtureScope {
            owner: snapshot.owner,
            original: Some(snapshot.entries),
            user_revision: snapshot.user_revision,
            authority: snapshot.authority,
        })
    }
}

impl TestPathFixtureScope {
    pub(crate) fn belongs_to(&self, path: &Arc<SearchPath>) -> bool {
        Arc::ptr_eq(&self.owner, path)
    }

    pub(crate) fn restore(mut self) -> Result<()> {
        self.restore_inner()
    }

    fn restore_inner(&mut self) -> Result<()> {
        let Some(original) = self.original.take() else {
            return Ok(());
        };
        let mut state = self
            .owner
            .paths
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        // A durable userpath change supersedes the local test path. The
        // fixture cannot resurrect the old setting or a revoked namespace.
        if state.user_revision != self.user_revision || state.user_authority != self.authority {
            return Err(changed());
        }
        if state.current != original {
            self.owner.refresh_generation().map_err(Error::other)?;
            state.current = original;
        }
        Ok(())
    }
}

impl Drop for TestPathFixtureScope {
    fn drop(&mut self) {
        let _ = self.restore_inner();
    }
}

fn changed() -> Error {
    Error::new(
        ErrorKind::PermissionDenied,
        "selected test fixture search path authority changed",
    )
}
