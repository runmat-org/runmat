#[derive(Debug, thiserror::Error)]
pub enum NativeExecutionError {
    #[error("native process output failed: {0}")]
    ProcessOutput(#[source] std::sync::Arc<crate::RawOutputError>),
    #[error("native metadata {operation:?} at {} failed: {source}", path.display())]
    MetadataIo {
        operation: MetadataIoOperation,
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// The run got no worker; the text is for the person.
    #[error("{text}")]
    NoWorker { reason: &'static str, text: String },
    /// A load signal called outside code that isn't allowed for the project.
    #[error("{0}")]
    OutsideCode(Box<crate::OutsideCodeNotAllowed>),
    #[error("native execution was cancelled")]
    Cancelled,
    #[error("{}", task_cancelled(*task_id, *cancellation, *quiescence, *wall_limit_millis))]
    TaskCancelled {
        task_id: runmat_execution::TaskId,
        cancellation: runmat_execution_runner::TaskCancellation,
        quiescence: crate::NativeTaskQuiescence,
        /// The limit on the task's own duration, when it had one.
        wall_limit_millis: Option<u64>,
    },
    #[error("{diagnostic}")]
    CheckpointDelivery {
        diagnostic: String,
        evidence: Box<crate::NativeCheckpointEvidence>,
    },
    #[error("invalid native execution configuration: {0}")]
    Configuration(String),
    #[error("native process host failed: {0}")]
    Host(#[from] runmat_process_host::ProcessHostError),
    #[error("remote worker channel failed: {source}")]
    RemoteChannel {
        #[source]
        source: std::sync::Arc<NativeExecutionError>,
    },
    #[error("local supervisor transport failed: {source}")]
    SupervisorTransport {
        #[source]
        source: std::io::Error,
    },
    #[error("local supervisor startup failed: {cause}; {}; stderr={stderr}", startup_exit(.exit))]
    SupervisorStartup {
        #[source]
        cause: Box<NativeExecutionError>,
        exit: Option<runmat_process_host::ProcessExit>,
        stderr: Box<runmat_process_host::ProcessOutputSnapshot>,
    },
    #[error("local supervisor rejected the request ({code}): {message}")]
    SupervisorRejected { code: String, message: String },
    #[error("native bounded encoding failed: {0}")]
    Encoding(#[from] runmat_canonical_codec::CanonicalCodecError),
    #[error("native execution protocol failed: {0}")]
    Protocol(String),
    /// A part of the run reached its own fixed time limit; the text is complete.
    #[error("{0}")]
    TimeLimit(String),
    #[error("native simulation operation accounting failed: {0}")]
    Usage(#[from] runmat_simulation_usage::LedgerError),
    #[error(
        "cooperative rank solving has no parent-owned operation grants for an admitted FEA run"
    )]
    UnsupportedMeteredCooperative,
    #[error("portable execution driver failed: {0}")]
    Driver(runmat_execution_runner::RunnerError),
    /// A typed resource refusal: a plan that fits no admitted path, or a task whose memory or
    /// scratch request exceeds what the target pool offers.
    #[error("{}", resource_failure(.0))]
    Resource(runmat_analysis_fea::planning::resource::ResourcePlanningError),
}

/// A task that ran out of time names its limit; every other cancellation keeps its evidence.
fn task_cancelled(
    task_id: runmat_execution::TaskId,
    cancellation: runmat_execution_runner::TaskCancellation,
    quiescence: crate::NativeTaskQuiescence,
    wall_limit_millis: Option<u64>,
) -> String {
    use runmat_execution_runner::TaskCancellationCause;
    match (cancellation.cause, wall_limit_millis) {
        (TaskCancellationCause::WallTime { .. }, Some(limit)) => {
            crate::limit_text::task(std::time::Duration::from_millis(limit))
        }
        (TaskCancellationCause::Deadline, _) => crate::limit_text::cluster_time(),
        _ => format!(
            "native task {task_id} was cancelled: {cancellation:?}; quiescence={quiescence:?}"
        ),
    }
}

/// The refusal for memory is a complete sentence for the person who runs the study.
fn resource_failure(
    error: &runmat_analysis_fea::planning::resource::ResourcePlanningError,
) -> String {
    use runmat_analysis_fea::planning::resource::{
        ResourcePlanningError, RESIDENT_MEMORY_RESOURCE, THERMAL_PUBLICATION_RESOURCE,
    };
    match error {
        ResourcePlanningError::AccuracyCeiling {
            resource: RESIDENT_MEMORY_RESOURCE | THERMAL_PUBLICATION_RESOURCE,
            ..
        } => error.to_string(),
        error => format!("FEA resource planning failed: {error}"),
    }
}

impl From<runmat_execution_runner::RunnerError> for NativeExecutionError {
    /// A pool refusal for memory or scratch is the typed memory-budget error, with the bytes
    /// the task needs and the bytes the pool offers; every other driver failure stays a driver
    /// error.
    fn from(error: runmat_execution_runner::RunnerError) -> Self {
        match error {
            runmat_execution_runner::RunnerError::PoolCapacity(refusal)
                if refusal.exceeds_memory() =>
            {
                Self::Resource(
                    runmat_analysis_fea::planning::resource::ResourcePlanningError::MemoryBudget {
                        required_memory_bytes: refusal.requested_memory_bytes,
                        available_memory_bytes: refusal.pool_memory_bytes,
                        required_scratch_bytes: refusal.requested_scratch_bytes,
                        available_scratch_bytes: refusal.pool_scratch_bytes,
                    },
                )
            }
            error => Self::Driver(error),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetadataIoOperation {
    PreparePrivateDirectory,
    AtomicReplacement,
}

pub type NativeExecutionResult<T> = Result<T, NativeExecutionError>;

impl From<crate::RawOutputError> for NativeExecutionError {
    fn from(error: crate::RawOutputError) -> Self {
        Self::ProcessOutput(std::sync::Arc::new(error))
    }
}

fn startup_exit(exit: &Option<runmat_process_host::ProcessExit>) -> String {
    match exit {
        Some(exit) => format!("exit={exit:?}"),
        None => {
            "no exit seen within one second after its output closed, it may still be running".into()
        }
    }
}
