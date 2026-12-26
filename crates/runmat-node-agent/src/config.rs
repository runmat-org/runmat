use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{AgentError, AgentResult};

pub use runmat_server_client::endpoint::ServerEndpoint;

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub state_directory: PathBuf,
    pub server_url: String,
    pub runmat_executable: PathBuf,
    pub heartbeat_interval: Duration,
    pub heartbeat_ttl: Duration,
    pub drain_timeout: Duration,
    /// At most this many allocations at a time. Without it, the cores, memory, disk and GPUs of
    /// the machine decide alone.
    pub maximum_allocations: Option<usize>,
    pub trust_tier: runmat_execution::security::ExecutionTrustTier,
}

impl AgentConfig {
    pub const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
    pub const DEFAULT_HEARTBEAT_TTL: Duration = Duration::from_secs(60);
    pub const DEFAULT_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);
    /// The most allocations of which a node keeps records, whatever its size.
    pub(crate) const RETAINED_ALLOCATIONS: usize = 1024;

    pub fn default_state_directory() -> AgentResult<PathBuf> {
        dirs::data_local_dir()
            .map(|path| path.join("runmat").join("node-agent"))
            .ok_or_else(|| AgentError::Configuration("no local data directory".to_string()))
    }

    pub fn validate(&self) -> AgentResult<()> {
        ServerEndpoint::parse(&self.server_url)?;
        if !self.state_directory.is_absolute()
            || !self.runmat_executable.is_absolute()
            || !self.runmat_executable.is_file()
            || self.heartbeat_interval.is_zero()
            || self.heartbeat_ttl <= self.heartbeat_interval
            || self.drain_timeout.is_zero()
            || self.maximum_allocations == Some(0)
        {
            return Err(AgentError::Configuration(
                "paths, heartbeat, drain, or allocation bounds are invalid".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn allocation_limit(&self) -> usize {
        self.maximum_allocations
            .unwrap_or(Self::RETAINED_ALLOCATIONS)
            .min(Self::RETAINED_ALLOCATIONS)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AgentFileConfig {
    pub server_url: String,
    pub runmat_executable: PathBuf,
    pub state_directory: PathBuf,
    pub heartbeat_interval_seconds: u64,
    pub heartbeat_ttl_seconds: u64,
    pub drain_timeout_seconds: u64,
    /// Written only if someone has set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum_allocations: Option<usize>,
    pub trust_tier: runmat_execution::security::ExecutionTrustTier,
}

impl AgentFileConfig {
    pub fn from_runtime(config: &AgentConfig) -> Self {
        Self {
            server_url: config.server_url.clone(),
            runmat_executable: config.runmat_executable.clone(),
            state_directory: config.state_directory.clone(),
            heartbeat_interval_seconds: config.heartbeat_interval.as_secs(),
            heartbeat_ttl_seconds: config.heartbeat_ttl.as_secs(),
            drain_timeout_seconds: config.drain_timeout.as_secs(),
            maximum_allocations: config.maximum_allocations,
            trust_tier: config.trust_tier,
        }
    }

    pub fn into_runtime(self) -> AgentResult<AgentConfig> {
        let config = AgentConfig {
            state_directory: self.state_directory,
            server_url: self.server_url,
            runmat_executable: self.runmat_executable,
            heartbeat_interval: Duration::from_secs(self.heartbeat_interval_seconds),
            heartbeat_ttl: Duration::from_secs(self.heartbeat_ttl_seconds),
            drain_timeout: Duration::from_secs(self.drain_timeout_seconds),
            maximum_allocations: self.maximum_allocations,
            trust_tier: self.trust_tier,
        };
        config.validate()?;
        Ok(config)
    }

    /// The settings of an installed service, for installing it again. Everything stays except a
    /// limit of one allocation and a report every 15 seconds, because earlier versions wrote both
    /// into every file by themselves.
    pub fn for_reinstall(mut self) -> Self {
        self.maximum_allocations = self.maximum_allocations.filter(|limit| *limit != 1);
        if self.heartbeat_interval_seconds == 15 {
            self.heartbeat_interval_seconds = AgentConfig::DEFAULT_HEARTBEAT_INTERVAL.as_secs();
        }
        self
    }

    pub fn load(path: &std::path::Path) -> AgentResult<Self> {
        let bytes = std::fs::read(path)?;
        serde_json::from_slice(&bytes).map_err(Into::into)
    }

    pub fn encode_pretty(&self) -> AgentResult<Vec<u8>> {
        serde_json::to_vec_pretty(self).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_limit_that_was_set_is_read_and_written() {
        let text = |limit: &str| {
            format!(
                r#"{{"serverUrl":"https://api.runmat.com","runmatExecutable":"/runmat",
                "stateDirectory":"/state","heartbeatIntervalSeconds":30,
                "heartbeatTtlSeconds":60,"drainTimeoutSeconds":30,{limit}
                "trustTier":"customer-trusted"}}"#
            )
        };
        for (limit, expected) in [("", None), (r#""maximumAllocations":1,"#, Some(1))] {
            let config: AgentFileConfig = serde_json::from_str(&text(limit)).unwrap();
            assert_eq!(config.maximum_allocations, expected);
            let written = String::from_utf8(config.encode_pretty().unwrap()).unwrap();
            assert_eq!(written.contains("maximumAllocations"), expected.is_some());
        }
        // Installing again removes a limit of 1 and nothing else.
        for (limit, kept) in [(1, None), (3, Some(3))] {
            let limit = format!(r#""maximumAllocations":{limit},"#);
            let before: AgentFileConfig = serde_json::from_str(&text(&limit)).unwrap();
            let after = before.clone().for_reinstall();
            assert_eq!(after.maximum_allocations, kept);
            let maximum_allocations = before.maximum_allocations;
            assert_eq!(
                before,
                AgentFileConfig {
                    maximum_allocations,
                    ..after
                }
            );
        }
    }

    #[test]
    fn installing_again_shortens_only_the_interval_of_earlier_versions() {
        let load = |interval: &str| {
            serde_json::from_str::<AgentFileConfig>(&format!(
                r#"{{"serverUrl":"https://api.runmat.com","runmatExecutable":"/runmat",
                "stateDirectory":"/state",{interval}"heartbeatTtlSeconds":60,
                "drainTimeoutSeconds":30,"trustTier":"customer-trusted"}}"#
            ))
        };
        for (before, after) in [(15, 5), (5, 5), (10, 10), (30, 30)] {
            let before = load(&format!(r#""heartbeatIntervalSeconds":{before},"#)).unwrap();
            assert_eq!(
                before.clone().for_reinstall(),
                AgentFileConfig {
                    heartbeat_interval_seconds: after,
                    ..before
                }
            );
        }
        let missing = load("").unwrap_err().to_string();
        assert!(missing.contains("heartbeatIntervalSeconds"), "{missing}");
    }
}
