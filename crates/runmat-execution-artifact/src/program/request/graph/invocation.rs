//! Captured invocation controls, separate from project execution policy.
use crate::{error::contract_error, ArtifactResult};
use runmat_execution::{console::ConsoleLimits, EnvironmentSnapshot};
use serde::{Deserialize, Serialize};

/// Largest pool a batch job's worker opens (MATLAB `Pool`).
pub const MAX_JOB_POOL_WORKERS: u32 = 2000;

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphInvocationControls {
    pub environment: EnvironmentSnapshot,
    #[serde(deserialize_with = "runmat_execution::console::deserialize_controls")]
    pub console: Option<ConsoleLimits>,
    /// Absolute working directory a durable batch job starts in. Present
    /// only for local jobs whose client resolved MATLAB `CurrentFolder`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_folder: Option<String>,
    /// `[min max]` workers of the pool a durable batch job's worker opens
    /// for the job's parfor, spmd and parfeval (MATLAB `Pool`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool: Option<[u32; 2]>,
    /// Computational threads the job's worker starts with (MATLAB cluster
    /// `NumThreads`). `None` keeps the worker's automatic selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_threads: Option<u32>,
    /// `taskStartup.m` and `taskFinish.m` the client found in the job's
    /// `AdditionalPaths` or the installation's `toolbox/parallel/user`
    /// folder. The worker runs one only when `AttachedFiles` has none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_hooks: Vec<runmat_execution::SearchPathTaskHook>,
}

impl GraphInvocationControls {
    pub fn matches_original(
        controls: Option<&Self>,
        environment: &EnvironmentSnapshot,
        console: Option<ConsoleLimits>,
    ) -> bool {
        match controls {
            Some(controls) => controls.environment == *environment && controls.console == console,
            None => environment.entries().is_empty() && console.is_none(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.environment.entries().is_empty()
            && self.console.is_none()
            && self.current_folder.is_none()
            && self.pool.is_none()
            && self.num_threads.is_none()
            && self.task_hooks.is_empty()
    }

    pub fn validate(&self) -> ArtifactResult<()> {
        self.environment.validate().map_err(contract_error)?;
        if let Some(folder) = &self.current_folder {
            if folder.is_empty() || folder.contains('\0') || folder.len() > 32 * 1024 {
                return Err(crate::ArtifactError::Invalid(
                    "invalid captured job CurrentFolder".into(),
                ));
            }
        }
        if let Some([minimum, maximum]) = self.pool {
            if minimum == 0 || minimum > maximum || maximum > MAX_JOB_POOL_WORKERS {
                return Err(crate::ArtifactError::Invalid(
                    "invalid captured job Pool range".into(),
                ));
            }
        }
        if self.num_threads == Some(0) {
            return Err(crate::ArtifactError::Invalid(
                "invalid captured job NumThreads".into(),
            ));
        }
        if let Some(console) = self.console {
            console.validate().map_err(contract_error)?;
        }
        runmat_execution::SearchPathTaskHook::validate_all(&self.task_hooks)
            .map_err(contract_error)?;
        Ok(())
    }

    pub fn minimum_memory_bytes(&self) -> ArtifactResult<u64> {
        runmat_execution::console::invocation_memory_bytes(&self.environment, self.console)
            .map_err(contract_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captured_controls_keep_exact_identity_bounds_and_explicit_console_absence() {
        let empty = EnvironmentSnapshot::default();
        let environment =
            EnvironmentSnapshot::new(vec![("FIXTURE".into(), "captured".into())]).unwrap();
        let limits = ConsoleLimits {
            max_records: 4,
            max_text_bytes: 1024,
        };
        let console = Some(limits);
        let controls = GraphInvocationControls {
            environment: environment.clone(),
            console,
            current_folder: None,
            pool: None,
            num_threads: None,
            task_hooks: Vec::new(),
        };
        controls.validate().unwrap();
        assert!(!controls.is_empty());
        assert!(GraphInvocationControls::matches_original(
            Some(&controls),
            &environment,
            console
        ));
        assert!(!GraphInvocationControls::matches_original(
            Some(&controls),
            &empty,
            console
        ));
        assert!(!GraphInvocationControls::matches_original(
            Some(&controls),
            &environment,
            None
        ));
        assert!(GraphInvocationControls::matches_original(
            None, &empty, None
        ));
        assert!(!GraphInvocationControls::matches_original(
            None,
            &environment,
            None
        ));
        assert!(!GraphInvocationControls::matches_original(
            None, &empty, console
        ));
        assert_eq!(
            controls.minimum_memory_bytes().unwrap(),
            environment
                .storage_profile()
                .unwrap()
                .minimum_memory_bytes()
                .unwrap()
                + limits.storage_profile().unwrap().minimum_memory_bytes
        );
        let bytes = serde_json::to_vec(&controls).unwrap();
        assert_eq!(
            serde_json::from_slice::<GraphInvocationControls>(&bytes).unwrap(),
            controls
        );
        assert!(serde_json::from_str::<GraphInvocationControls>(
            r#"{"environment":{"entries":[]}}"#
        )
        .is_err());
        assert!(serde_json::from_str::<GraphInvocationControls>(
            r#"{"environment":{"entries":[]},"console":{"max_records":0,"max_text_bytes":1}}"#
        )
        .is_err());
        let absent: GraphInvocationControls =
            serde_json::from_str(r#"{"environment":{"entries":[]},"console":null}"#).unwrap();
        assert!(absent.is_empty());
    }
}
