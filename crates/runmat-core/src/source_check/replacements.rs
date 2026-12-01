//! Apply analyzer byte edits through the selected provider's publication authority.
use runmat_execution::{CancellationToken, Digest};
use runmat_filesystem::{
    workspace::{
        unverified_commit, WorkspaceBudget, WorkspaceCaptureRequest, WorkspaceEdit,
        WorkspacePublicationId, WorkspacePublicationOutcome, WorkspacePublicationRequest,
        WorkspaceRevision, WorkspaceSnapshot,
    },
    workspace_access::{
        validate_workspace_publication_receipt, StreamedWorkspaceFileCapture, WorkspaceTransaction,
    },
    CapturedProviderPaths, FsProvider,
};
use runmat_runtime::{context::AnalyzerSourceEdits, RuntimeError};
use std::{
    io,
    path::{Path, PathBuf},
    sync::{Arc, Weak},
};

/// The run's workspace budget bounds every source-edit transaction.
fn budget() -> Result<WorkspaceBudget, RuntimeError> {
    runmat_runtime::analysis::workspace_budget()
        .map_err(|detail| failure("RunMat:CodeAnalyzer:FixWriteFailed", detail))
}

#[derive(Debug)]
struct SourceEditCancelled;

impl std::fmt::Display for SourceEditCancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("source edit was cancelled")
    }
}

impl std::error::Error for SourceEditCancelled {}

fn failure(id: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    runmat_runtime::build_runtime_error(format!("fix: {detail}"))
        .with_builtin("fix")
        .with_identifier(id)
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
}

fn io_failure(error: io::Error) -> RuntimeError {
    if error
        .get_ref()
        .is_some_and(|cause| cause.is::<SourceEditCancelled>())
    {
        return failure("RunMat:Cancelled", error);
    }
    if unverified_commit(&error).is_some() {
        return publication_unconfirmed("could not confirm source edit publication");
    }
    failure("RunMat:CodeAnalyzer:FixWriteFailed", error)
}

fn invalid(detail: &'static str) -> RuntimeError {
    failure("RunMat:CodeAnalyzer:InvalidReplacement", detail)
}

fn stale() -> RuntimeError {
    failure(
        "RunMat:CodeAnalyzer:StaleSource",
        "source changed after analysis; run codeIssues again",
    )
}

fn publication_unconfirmed(detail: impl std::fmt::Display) -> RuntimeError {
    failure("RunMat:CodeAnalyzer:FixPublicationUnconfirmed", detail)
}

pub(super) async fn apply(
    original_provider: Weak<dyn Send + Sync>,
    request: AnalyzerSourceEdits,
    token: CancellationToken,
) -> Result<(), RuntimeError> {
    let (selected, paths) =
        CapturedProviderPaths::capture(&[request.path.as_path()]).map_err(io_failure)?;
    if !selected.matches_provider_identity(&original_provider) {
        return Err(failure(
            "RunMat:CodeAnalyzer:SelectedProviderMismatch",
            "the report belongs to a different source provider; run codeIssues again",
        ));
    }
    let [path]: [PathBuf; 1] = paths
        .try_into()
        .map_err(|_| invalid("expected exactly one selected source path"))?;
    let check_lease = || selected.check();
    let check = || {
        if token.is_cancelled() {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                SourceEditCancelled,
            ));
        }
        check_lease()
    };
    apply_on(selected.provider(), path, request, check, check_lease).await
}

async fn apply_on(
    provider: &Arc<dyn FsProvider>,
    path: PathBuf,
    request: AnalyzerSourceEdits,
    check: impl Fn() -> io::Result<()>,
    mut check_recovery_lease: impl FnMut() -> io::Result<()>,
) -> Result<(), RuntimeError> {
    let budget = budget()?;
    if !provider.path_namespace().is_absolute(&request.path)
        || path != request.path
        || !path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
        || request.edits.is_empty()
        || request.edits.len() as u64 > budget.max_entries()
    {
        return Err(invalid(
            "select a checked .m source and at least one reviewed edit",
        ));
    }
    let parent = path
        .parent()
        .ok_or_else(|| invalid("source has no parent directory"))?;
    let name = Path::new(
        path.file_name()
            .ok_or_else(|| invalid("source has no filename"))?,
    );
    check().map_err(io_failure)?;
    // Ask the actual provider about the original file before opening a
    // writable scope. An absent report path is not permission to create it.
    if let Err(error) = provider.metadata(&path).await {
        return Err(if error.kind() == io::ErrorKind::NotFound {
            stale()
        } else {
            io_failure(error)
        });
    }
    check().map_err(io_failure)?;
    let outcome = match provider.workspace_access(parent, true, budget.max_bytes()) {
        Ok(access) => {
            let inventory = access
                .capture(capture(".".into(), &budget), budget.max_bytes())
                .map_err(io_failure)?;
            let publication = prepare(inventory, ".".into(), name, request)?;
            check().map_err(io_failure)?;
            let id = publication.id;
            let outcome = access
                .publish(publication, budget.max_bytes())
                .map_err(io_failure)?;
            validate_workspace_publication_receipt(id, outcome).map_err(publication_unconfirmed)?
        }
        Err(error) if error.kind() == io::ErrorKind::Unsupported => {
            let streamed = WorkspaceTransaction::capture_streamed_file_for_edit(
                provider,
                parent,
                name,
                budget.max_bytes(),
                &mut || check(),
            )
            .await
            .map_err(io_failure)?;
            match streamed {
                StreamedWorkspaceFileCapture::Captured {
                    file,
                    revision,
                    wire_selection,
                } => {
                    let publication = prepare_write(
                        parent.into(),
                        name,
                        Vec::new(),
                        revision,
                        file.bytes,
                        request,
                    )?;
                    let staged = WorkspaceTransaction::stage_streamed_edits(
                        provider,
                        &publication,
                        &wire_selection,
                        budget,
                        &mut || check(),
                    )
                    .await
                    .map_err(io_failure)?;
                    // Only the selected lease may recover the original receipt.
                    // User cancellation does not retract an already dispatched finish.
                    staged
                        .finish_with_recovery_authority(&mut || check(), &mut check_recovery_lease)
                        .await
                        .map_err(io_failure)?
                }
                StreamedWorkspaceFileCapture::Missing | StreamedWorkspaceFileCapture::Conflict => {
                    return Err(stale());
                }
                StreamedWorkspaceFileCapture::Unavailable => {
                    apply_local_transaction(
                        provider.as_ref(),
                        parent,
                        name,
                        request,
                        &check,
                        &mut check_recovery_lease,
                        error,
                    )
                    .await?
                }
            }
        }
        Err(error) => return Err(io_failure(error)),
    };
    match outcome {
        WorkspacePublicationOutcome::Published { .. }
        | WorkspacePublicationOutcome::CommittedPendingRecovery { .. } => Ok(()),
        WorkspacePublicationOutcome::Conflict { .. } => Err(stale()),
        WorkspacePublicationOutcome::DurabilityIndeterminate { .. } => Err(failure(
            "RunMat:CodeAnalyzer:FixPublicationUnconfirmed",
            "source edit is visible but the provider has not confirmed durability",
        )),
        WorkspacePublicationOutcome::IdReused => Err(failure(
            "RunMat:CodeAnalyzer:FixWriteFailed",
            "source edit publication identity was already used",
        )),
    }
}

async fn apply_local_transaction(
    provider: &dyn FsProvider,
    parent: &Path,
    name: &Path,
    request: AnalyzerSourceEdits,
    check: impl Fn() -> io::Result<()>,
    mut check_recovery_lease: impl FnMut() -> io::Result<()>,
    unsupported: io::Error,
) -> Result<WorkspacePublicationOutcome, RuntimeError> {
    // A live in-process store can supply atomic revision-bound operations
    // without exposing synchronous workspace access. Only an explicitly
    // local async host may use the callback equivalents.
    let local = provider.local_workspace_authority();
    if local.is_none() && !provider.supports_local_async_workspace() {
        return Err(io_failure(unsupported));
    }
    check().map_err(io_failure)?;
    let budget = budget()?;
    let capture_request = capture(parent.into(), &budget);
    let inventory = match local {
        Some(local) => local.capture_local(capture_request),
        None => provider.capture_workspace(capture_request).await,
    }
    .map_err(io_failure)?;
    if inventory.root != parent {
        return Err(invalid(
            "the provider returned a different source directory",
        ));
    }
    let publication = prepare(inventory, parent.into(), name, request)?;
    check().map_err(io_failure)?;
    let published = match local {
        Some(local) => local.publish_local(publication.clone(), budget),
        None => {
            provider
                .publish_workspace(publication.clone(), budget)
                .await
        }
    };
    match published
        .and_then(|outcome| validate_workspace_publication_receipt(publication.id, outcome))
    {
        Ok(outcome) => Ok(outcome),
        Err(error) => {
            if check_recovery_lease().is_ok() {
                let result = match local {
                    Some(local) => local.lookup_local(&publication),
                    None => provider.lookup_workspace_publication(&publication).await,
                };
                if check_recovery_lease().is_ok() {
                    if let Ok(Some(outcome)) = result {
                        if let Ok(outcome) =
                            validate_workspace_publication_receipt(publication.id, outcome)
                        {
                            return Ok(outcome);
                        }
                    }
                }
            }
            Err(publication_unconfirmed(format_args!(
                "could not confirm source edit publication: {error}"
            )))
        }
    }
}

fn capture(root: PathBuf, budget: &WorkspaceBudget) -> WorkspaceCaptureRequest {
    WorkspaceCaptureRequest {
        root,
        excluded_subtrees: Vec::new(),
        max_files: budget.capture_files(),
        max_bytes: budget.max_bytes(),
    }
}

fn prepare(
    snapshot: WorkspaceSnapshot,
    root: PathBuf,
    name: &Path,
    request: AnalyzerSourceEdits,
) -> Result<WorkspacePublicationRequest, RuntimeError> {
    // A provider may keep its own subtrees out of every capture (a native
    // workspace excludes its publication journal). The edited file must not be
    // in one, and the publication names the same exclusions as the revision.
    if snapshot
        .excluded_subtrees
        .iter()
        .any(|excluded| name.starts_with(excluded))
    {
        return Err(invalid("the provider excluded the edited source"));
    }
    let excluded_subtrees = snapshot.excluded_subtrees;
    let mut versions = snapshot
        .files
        .into_iter()
        .filter(|entry| entry.path == name);
    let original = versions.next().ok_or_else(stale)?;
    if versions.next().is_some() {
        return Err(invalid(
            "the provider returned more than one captured source",
        ));
    }
    prepare_write(
        root,
        name,
        excluded_subtrees,
        snapshot.revision,
        original.bytes,
        request,
    )
}

fn prepare_write(
    root: PathBuf,
    name: &Path,
    excluded_subtrees: Vec<PathBuf>,
    revision: WorkspaceRevision,
    original: Vec<u8>,
    mut request: AnalyzerSourceEdits,
) -> Result<WorkspacePublicationRequest, RuntimeError> {
    if Digest::sha256(&original) != request.source_revision {
        return Err(stale());
    }
    let source =
        std::str::from_utf8(&original).map_err(|_| invalid("the captured source is not UTF-8"))?;
    request
        .edits
        .sort_unstable_by_key(|edit| (edit.range.start, edit.range.end));
    let mut last_start = None;
    let mut cursor = 0;
    let mut final_size = source.len();
    for edit in &request.edits {
        if edit.range.start < cursor
            || last_start == Some(edit.range.start)
            || source.get(edit.range.clone()).is_none()
        {
            return Err(invalid(
                "source edits overlap or do not name valid UTF-8 ranges",
            ));
        }
        final_size = final_size
            .checked_sub(edit.range.len())
            .and_then(|size| size.checked_add(edit.text.len()))
            .ok_or_else(|| invalid("source edit size overflow"))?;
        last_start = Some(edit.range.start);
        cursor = edit.range.end;
    }
    if final_size as u64 > budget()?.max_bytes() {
        return Err(invalid(
            "edited source exceeds the provider publication limit",
        ));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(final_size)
        .map_err(|_| invalid("cannot allocate the edited source"))?;
    let mut cursor = 0;
    for edit in request.edits {
        bytes.extend_from_slice(&source.as_bytes()[cursor..edit.range.start]);
        bytes.extend_from_slice(edit.text.as_bytes());
        cursor = edit.range.end;
    }
    bytes.extend_from_slice(&source.as_bytes()[cursor..]);
    Ok(WorkspacePublicationRequest {
        id: WorkspacePublicationId::new(),
        root,
        excluded_subtrees,
        expected_revision: revision,
        edits: vec![WorkspaceEdit::Write {
            path: name.into(),
            bytes,
        }],
    })
}

#[cfg(test)]
mod tests;
