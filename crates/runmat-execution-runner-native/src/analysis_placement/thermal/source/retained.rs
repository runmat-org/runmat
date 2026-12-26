//! A thermal completion that is held unchanged, with the proof that it was replayed.
use std::ops::Deref;
use std::sync::OnceLock;

use runmat_analysis_execution::{
    import_thermal_study_completion, AnalysisBridgeResult, CompletedThermalStudy,
};
use runmat_execution_artifact::cache::CacheImport;

/// One completion and whether its own objects reproduce it.
///
/// Nothing can change the completion once it is in here: the fields are private to this file, it
/// can only be read, and it has no interior mutability (checked in `tests/one_replay.rs`). The
/// type is not `Clone`: a copy of the completion starts in a new value, without the proof.
pub(super) struct RetainedCompletion {
    completed: CompletedThermalStudy,
    replayed: OnceLock<Replayed>,
}

/// Made only by [`RetainedCompletion::replay_once`], after the replay matched.
struct Replayed;

/// Why a completion has no proof.
pub(super) enum ReplayFailure {
    Import(runmat_analysis_execution::AnalysisBridgeError),
    Different,
}

impl RetainedCompletion {
    pub(super) fn new(completed: CompletedThermalStudy) -> Self {
        Self {
            completed,
            replayed: OnceLock::new(),
        }
    }

    /// Replays the completion's original phases from `objects` and compares the result with it.
    ///
    /// A replay that matched is not repeated. It is a function of the completion, which cannot
    /// change here, and of the objects the completion names by digest, which the caller verifies
    /// on every use. A replay that failed leaves no proof, so the next call replays again.
    pub(super) fn replay_once(&self, objects: &impl CacheImport) -> Result<(), ReplayFailure> {
        if self.replayed.get().is_some() {
            return Ok(());
        }
        let replay = self.replay(objects).map_err(ReplayFailure::Import)?;
        if replay != self.completed {
            return Err(ReplayFailure::Different);
        }
        self.replayed.get_or_init(|| Replayed);
        Ok(())
    }

    fn replay(&self, objects: &impl CacheImport) -> AnalysisBridgeResult<CompletedThermalStudy> {
        #[cfg(test)]
        REPLAYS.with(|replays| replays.set(replays.get() + 1));
        import_thermal_study_completion(
            objects,
            self.completed.preparation(),
            self.completed.result_closures().to_vec(),
        )
    }

    #[cfg(test)]
    pub(super) fn is_replayed(&self) -> bool {
        self.replayed.get().is_some()
    }
}

impl Deref for RetainedCompletion {
    type Target = CompletedThermalStudy;

    fn deref(&self) -> &Self::Target {
        &self.completed
    }
}

#[cfg(test)]
thread_local! {
    /// Replays this thread started, for tests that count them.
    pub(super) static REPLAYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
