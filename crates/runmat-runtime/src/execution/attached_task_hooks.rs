//! Capture explicit task hook files from the submitting command's pinned
//! project. The retained Graph stager receives text and a digest, not paths.

use std::{
    future::{poll_fn, Future},
    path::{Path, PathBuf},
    task::Poll,
};

use crate::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, WorkerTaskHook,
};
use runmat_execution::{cancellation::CancellationToken, Digest, JobHandle};

use super::{
    admit_execution_supervisor_with, AdmittedExecutionSupervisor, DeferredCall, DurableJobOptions,
    ExecutionServiceError, RootedValueLease,
};

pub struct CapturedExplicitTaskHooks {
    files: Vec<(WorkerTaskHook, Digest, String)>,
    original: CancellationToken,
}

pub const MAX_EXPLICIT_TASK_HOOK_BYTES: u64 = 1024 * 1024;
pub const MAX_EXPLICIT_TASK_HOOK_PATH_BYTES: usize = 4096;

/// Capture under the submitting command, then admit only those immutable
/// attachments into the same local retained job as the callable.
pub fn submit_job_with_task_hook_inputs_in_context(
    call: DeferredCall,
    options: DurableJobOptions,
    paths: Vec<PathBuf>,
    runtime: &RuntimeContext,
) -> Result<AdmittedExecutionSupervisor<'_, JobHandle, ExecutionServiceError>, ExecutionServiceError>
{
    let original = runtime.cancellation();
    let roots = RootedValueLease::for_deferred_invocation_in_context(&call.invocation, runtime)?;
    admit_execution_supervisor_with(runtime, move || async move {
        let _roots = roots;
        let hooks = CapturedExplicitTaskHooks::capture(runtime, original, paths).await?;
        runtime
            .execution()
            .submit_job_with_captured_task_hooks(call, options, hooks)
    })
}

impl CapturedExplicitTaskHooks {
    /// Move only the checked immutable metadata and bytes into the native
    /// submission. Worker-side decoding independently checks the staged object.
    pub fn into_sources(
        self,
    ) -> (
        CancellationToken,
        impl Iterator<Item = (WorkerTaskHook, Digest, String)>,
    ) {
        (self.original, self.files.into_iter())
    }

    async fn capture(
        runtime: &RuntimeContext,
        original: CancellationToken,
        paths: Vec<PathBuf>,
    ) -> Result<Self, ExecutionServiceError> {
        const LIMITATION: &str =
            "attached task hooks require unbounded capture of pinned project inputs";
        let session = runtime.session_lease();
        let check = || {
            if original.is_cancelled() {
                return Err(ExecutionServiceError::Cancelled);
            }
            if !original.same_generation(&runtime.cancellation())
                || !crate::context::legacy::read_active(|active| {
                    active.is_some_and(|active| {
                        session.ptr_eq(&active.session_lease())
                            && original.same_generation(&active.cancellation())
                            && std::rc::Rc::ptr_eq(runtime.execution(), active.execution())
                            && runtime.program_revision() == active.program_revision()
                    })
                })
            {
                return Err(ExecutionServiceError::ForeignScope);
            }
            require_unbounded_workspace(Some(runtime), "batch", LIMITATION).map_err(Into::into)
        };
        check()?;
        if !(1..=2).contains(&paths.len()) {
            return Err(refused(
                "supply one or two explicitly pinned task hook files",
            ));
        }
        let paths = paths
            .iter()
            .map(|path| checked_role(path).map(|kind| (kind, path)))
            .collect::<Result<Vec<_>, _>>()?;
        if paths.len() == 2 && paths[0].0 == paths[1].0 {
            return Err(refused("each task hook can be attached only once"));
        }
        let input = runmat_filesystem::SelectedPinnedInputView::capture()
            .map_err(|cause| refused(&cause.to_string()))?;
        let mut files = Vec::with_capacity(paths.len());
        let mut remaining = MAX_EXPLICIT_TASK_HOOK_BYTES;
        for (kind, path) in paths {
            let mut pending = std::pin::pin!(input.read(path, remaining));
            let mut cancelled = std::pin::pin!(original.cancelled());
            let bytes = poll_fn(|cx| {
                check()?;
                if cancelled.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(Err(ExecutionServiceError::Cancelled));
                }
                match pending.as_mut().poll(cx) {
                    Poll::Pending => Poll::Pending,
                    Poll::Ready(result) => {
                        check()?;
                        Poll::Ready(result.map_err(|cause| refused(&cause.to_string())))
                    }
                }
            })
            .await?;
            remaining = remaining
                .checked_sub(bytes.len() as u64)
                .ok_or_else(|| refused("attached task hooks exceed the capture bound"))?;
            let digest = Digest::sha256(&bytes);
            let text =
                String::from_utf8(bytes).map_err(|_| refused("task hook source is not UTF-8"))?;
            files.push((kind, digest, text));
        }
        check()?;
        Ok(Self { files, original })
    }
}

fn checked_role(path: &Path) -> Result<WorkerTaskHook, ExecutionServiceError> {
    // Use the selected provider's project namespace. Do not interpret native
    // drive syntax or use it to select another project or an ambient directory.
    let path_text = path
        .to_str()
        .ok_or_else(|| refused("task hook path is not UTF-8"))?;
    if path_text.len() > MAX_EXPLICIT_TASK_HOOK_PATH_BYTES
        || path_text.contains(['\\', ':', '\0'])
        || path_text.split('/').any(|part| part == "..")
    {
        return Err(refused("task hook path must be in the selected project"));
    }
    [WorkerTaskHook::Startup, WorkerTaskHook::Finish]
        .into_iter()
        .find(|kind| {
            path.file_name()
                .is_some_and(|entry| entry == kind.file_name())
        })
        .ok_or_else(|| {
            refused(
                "only explicit taskStartup.m and taskFinish.m files are supported by this capture",
            )
        })
}

fn refused(reason: &str) -> ExecutionServiceError {
    ExecutionServiceError::Failed(format!("batch AttachedFiles: {reason}"))
}
