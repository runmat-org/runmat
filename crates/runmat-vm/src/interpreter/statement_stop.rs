//! One selected script frame's actual stop and release boundary.

use crate::{Bytecode, BytecodeSourceRef, SelectedStatementSite};
use futures::channel::oneshot;
use runmat_execution::{CancellationToken, FunctionBindingOrigin};
use runmat_runtime::context::host_allocation::require_unbounded_workspace;
use runmat_runtime::context::{RuntimeContext, RuntimeContextLocalId};
use runmat_runtime::{build_runtime_error, GpuGatherRetry, RuntimeError};
use runmat_types::ProgramPointId;

#[derive(Debug)]
pub(crate) struct StatementStop {
    hit: oneshot::Sender<PausedScriptStatement>,
    pause: PausedScriptStatement,
    receive: oneshot::Receiver<Release>,
    runtime: RuntimeContextLocalId,
    cancellation: CancellationToken,
}

#[derive(Debug)]
pub struct PausedScriptStatement {
    line: u64,
    pc: usize,
    origin: FunctionBindingOrigin,
    point: ProgramPointId,
    source: runmat_runtime::source_context::RuntimeSourceRef,
    release: oneshot::Sender<Release>,
}

#[derive(Debug)]
enum Release {
    Resume,
    Quit,
}

#[derive(Debug, thiserror::Error)]
#[error("the original paused script is no longer accepting a release")]
pub struct ScriptStatementReleaseError;

pub type ScriptStatementReached = oneshot::Receiver<PausedScriptStatement>;

impl PausedScriptStatement {
    pub fn line(&self) -> u64 {
        self.line
    }

    pub fn instruction_pc(&self) -> usize {
        self.pc
    }

    pub fn origin(&self) -> FunctionBindingOrigin {
        self.origin
    }

    /// Release the original frame at its current PC. The run reports its own
    /// terminal result; this receipt only acknowledges the accepted release.
    pub fn resume(self) -> Result<(), ScriptStatementReleaseError> {
        self.release
            .send(Release::Resume)
            .map_err(|_| ScriptStatementReleaseError)
    }

    /// Stop the paused invocation. This follows VM cancellation cleanup and
    /// does not execute the pending statement or enter a language catch.
    pub fn quit(self) -> Result<(), ScriptStatementReleaseError> {
        self.release
            .send(Release::Quit)
            .map_err(|_| ScriptStatementReleaseError)
    }
}

impl StatementStop {
    pub(crate) fn prepare(
        runtime: &RuntimeContext,
        site: &SelectedStatementSite<'_>,
    ) -> Result<(Box<Self>, ScriptStatementReached), RuntimeError> {
        let (hit, reached) = oneshot::channel();
        Ok((Self::with_observer(runtime, site, hit)?, reached))
    }

    pub(crate) fn with_observer(
        runtime: &RuntimeContext,
        site: &SelectedStatementSite<'_>,
        hit: oneshot::Sender<PausedScriptStatement>,
    ) -> Result<Box<Self>, RuntimeError> {
        let owner = runtime.local_identity();
        let cancellation = runtime.cancellation();
        check_authority(runtime, owner, &cancellation)?;
        let (release, receive) = oneshot::channel();
        Ok(Box::new(Self {
            hit,
            pause: PausedScriptStatement {
                line: site.line(),
                pc: site.range().start,
                origin: site.origin(),
                point: site.range().statement,
                source: site.source(),
                release,
            },
            receive,
            runtime: owner,
            cancellation,
        }))
    }

    pub(crate) fn check_authority(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        check_authority(runtime, self.runtime, &self.cancellation)
    }

    pub(crate) fn owns_pc(&self, pc: usize) -> bool {
        self.pause.pc == pc
    }

    pub(crate) async fn stop(
        self,
        runtime: &RuntimeContext,
        bytecode: &Bytecode,
    ) -> Result<(), RuntimeError> {
        self.check_authority(runtime)?;
        let (source, point, pc) = (self.pause.source, self.pause.point, self.pause.pc);
        let check_site = || {
            if bytecode.source_id != Some(BytecodeSourceRef::Runtime(source))
                || source.resolve_in(runtime).is_none()
                || bytecode.resume_points.get(&point) != Some(&pc)
            {
                Err(changed_authority())
            } else {
                Ok(())
            }
        };
        check_site()?;
        let Self {
            hit,
            pause,
            receive,
            runtime: owner,
            cancellation,
        } = self;
        // The only release sender travels in the actual reached event. A host
        // cannot resume an unstarted or different command with an integer PC.
        hit.send(pause)
            .map_err(|_| super::engine::cancellation_error())?;
        match receive.await {
            Ok(Release::Resume) => {
                check_authority(runtime, owner, &cancellation)?;
                check_site()
            }
            Ok(Release::Quit) | Err(_) => Err(super::engine::cancellation_error()),
        }
    }
}

pub(crate) fn check_unbounded(runtime: &RuntimeContext) -> Result<(), RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "selected statement pause",
        "the paused interpreter and release channels require an unrestricted workspace",
    )
}

fn check_authority(
    runtime: &RuntimeContext,
    owner: RuntimeContextLocalId,
    cancellation: &CancellationToken,
) -> Result<(), RuntimeError> {
    let check = || {
        if cancellation.is_cancelled() {
            Err(super::engine::cancellation_error())
        } else if runtime.local_identity() != owner
            || !cancellation.same_generation(&runtime.cancellation())
        {
            Err(changed_authority())
        } else {
            Ok(())
        }
    };
    check()?;
    check_unbounded(runtime)?;
    check()
}

fn changed_authority() -> RuntimeError {
    build_runtime_error("the original selected script changed before dispatch could continue")
        .with_identifier("RunMat:Debug:StaleStatementStop")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}
