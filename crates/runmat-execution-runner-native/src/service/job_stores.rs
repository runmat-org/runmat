//! Job stores (MATLAB cluster `JobStorageLocation`). The service's own
//! store keeps its configured bridge; every other store folder gets one
//! bridge to a supervisor running on that folder, started on first use.
//! Jobs submitted to or listed from another store remember it, so State,
//! wait, fetch, diary and cancel reach the store that holds the job.
use std::path::{Path, PathBuf};

use runmat_runtime::execution::ExecutionServiceError;

use crate::durable::DurableJobBridge;

/// One spelling per folder: no trailing separators or `.` components.
fn normalized(root: &Path) -> PathBuf {
    root.components().collect()
}

impl super::NativeExecutionService {
    /// The bridge to the job store in `root`; `None` or the service's own
    /// store selects the configured bridge.
    pub(super) fn store_bridge(
        &self,
        root: Option<&Path>,
    ) -> Result<DurableJobBridge, ExecutionServiceError> {
        let Some(root) = root.map(normalized).filter(|root| {
            self.job_storage_location
                .as_deref()
                .is_none_or(|own| normalized(own) != *root)
        }) else {
            return Ok(self.durable.clone());
        };
        if !root.is_absolute() {
            return Err(ExecutionServiceError::Failed(
                "JobStorageLocation must be an absolute folder".into(),
            ));
        }
        let mut state = self.state.lock().expect("native service poisoned");
        if let Some(bridge) = state.job_stores.get(&root) {
            return Ok(bridge.clone());
        }
        let bridge = DurableJobBridge::start_at_store(root.clone(), state.store_template.clone())?;
        state.job_stores.insert(root, bridge.clone());
        Ok(bridge)
    }

    /// The bridge to the store that holds job `id`.
    pub(super) fn job_bridge(
        &self,
        id: runmat_execution::JobId,
    ) -> Result<DurableJobBridge, ExecutionServiceError> {
        let root = self
            .state
            .lock()
            .expect("native service poisoned")
            .store_jobs
            .get(&id)
            .cloned();
        self.store_bridge(root.as_deref())
    }

    /// Remember that job `id` lives in `root` when that is another store.
    pub(super) fn record_store_job(&self, id: runmat_execution::JobId, root: Option<&Path>) {
        let Some(root) = root.map(normalized).filter(|root| {
            self.job_storage_location
                .as_deref()
                .is_none_or(|own| normalized(own) != *root)
        }) else {
            return;
        };
        self.state
            .lock()
            .expect("native service poisoned")
            .store_jobs
            .insert(id, root);
    }
}
