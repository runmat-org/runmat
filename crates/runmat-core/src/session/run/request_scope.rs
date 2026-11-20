//! Restore request-local session policy and source authority on completion or
//! cancellation. The guard borrows the session; it never snapshots workspace
//! values or retains an execution future.

use crate::session::source_scope::SourceCompositionScope;
use crate::session::{RunError, RunMatSession};

use super::{resolve_source_identity, ResolvedSourceInput};

pub(super) struct RequestExecutionScope<'a> {
    source: SourceCompositionScope<'a>,
    previous: RequestState,
}

struct RequestState {
    compatibility: runmat_parser::CompatMode,
    top_level_await: bool,
    dynamic_eval: bool,
    source_identity: Option<crate::abi::SourceIdentity>,
    primary: Option<crate::executable::CapturedPrimarySource>,
    workspace: crate::abi::WorkspaceHandle,
}

impl<'a> RequestExecutionScope<'a> {
    pub(super) async fn for_request(
        session: &'a mut RunMatSession,
        request: &crate::abi::ExecutionRequest,
        resolved: &ResolvedSourceInput,
    ) -> Result<Self, RunError> {
        let (primary_source, admitted_fullpath) = match (
            &request.source,
            resolved.fullpath_name.as_deref(),
            session.project_handoff.as_ref(),
        ) {
            (
                crate::abi::SourceInput::Path(_) | crate::abi::SourceInput::CapturedPath(_),
                Some(path),
                Some(handoff),
            ) => {
                let source = crate::executable::AdmittedProjectPrimary::issue(
                    &handoff.project,
                    std::path::Path::new(path),
                    &resolved.text,
                )
                .await
                .map_err(|error| {
                    RunError::Runtime(
                        runmat_runtime::build_runtime_error(error)
                            .with_identifier("RunMat:ExecutableSourceIdentity")
                            .build(),
                    )
                })?;
                let (captured, access_path) = source.into_request_parts();
                (captured, Some(access_path))
            }
            _ => (None, resolved.fullpath_name.clone()),
        };
        let mut scope = Self::enter(session);
        let session = scope.session();
        session.compat_mode = request.compatibility;
        session.top_level_await_enabled = request.host_policy.top_level_await;
        session.dynamic_eval_enabled = request.host_policy.dynamic_eval;
        session.active_source_name = resolved.display_name.clone();
        session.active_source_fullpath_name = admitted_fullpath;
        session.abi_workspace_handle = request.workspace;
        session.active_source_identity = resolve_source_identity(&request.source, &resolved.text);
        session.active_primary_source = primary_source;
        Ok(scope)
    }

    pub(super) fn enter(session: &'a mut RunMatSession) -> Self {
        let previous = RequestState {
            compatibility: session.compat_mode,
            top_level_await: session.top_level_await_enabled,
            dynamic_eval: session.dynamic_eval_enabled,
            source_identity: session.active_source_identity.take(),
            primary: session.active_primary_source.take(),
            workspace: session.abi_workspace_handle,
        };
        let source = SourceCompositionScope::enter(session);
        Self { source, previous }
    }

    pub(super) fn session(&mut self) -> &mut RunMatSession {
        self.source.session()
    }
}

impl Drop for RequestExecutionScope<'_> {
    fn drop(&mut self) {
        let previous = &mut self.previous;
        let session = self.source.session();
        session.compat_mode = previous.compatibility;
        session.top_level_await_enabled = previous.top_level_await;
        session.dynamic_eval_enabled = previous.dynamic_eval;
        session.active_source_identity = previous.source_identity.take();
        session.active_primary_source = previous.primary.take();
        session.abi_workspace_handle = previous.workspace;
    }
}
