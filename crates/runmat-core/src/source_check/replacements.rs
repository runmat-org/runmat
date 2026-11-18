//! Apply analyzer byte edits through the selected provider's publication authority.
use runmat_execution::{CancellationToken, Digest};
use runmat_filesystem::{
    capture_provider_path, capture_resource_lease_for_effect,
    workspace::{
        WorkspaceCaptureRequest, WorkspaceEdit, WorkspacePublicationId,
        WorkspacePublicationOutcome, WorkspacePublicationRequest, WorkspaceSnapshot,
        MAX_WORKSPACE_PUBLICATION_BYTES, MAX_WORKSPACE_PUBLICATION_EDITS,
    },
    FsProvider,
};
use runmat_runtime::{context::AnalyzerSourceEdits, RuntimeError};
use std::{
    io,
    path::{Path, PathBuf},
};

const MAX_BYTES: u64 = MAX_WORKSPACE_PUBLICATION_BYTES as u64;

fn failure(id: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    runmat_runtime::build_runtime_error(format!("fix: {detail}"))
        .with_builtin("fix")
        .with_identifier(id)
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
}

fn io_failure(error: io::Error) -> RuntimeError {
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

pub(super) async fn apply(
    request: AnalyzerSourceEdits,
    token: CancellationToken,
) -> Result<(), RuntimeError> {
    let (provider, path) = capture_provider_path(&request.path).map_err(io_failure)?;
    let lease = capture_resource_lease_for_effect(provider.clone()).map_err(io_failure)?;
    let check = || {
        if token.is_cancelled() {
            return Err(failure("RunMat:Cancelled", "source edit was cancelled"));
        }
        if lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(failure(
                "RunMat:CodeAnalyzer:FixWriteFailed",
                "filesystem authority was revoked",
            ));
        }
        Ok(())
    };
    apply_on(provider.as_ref(), path, request, check).await
}

async fn apply_on(
    provider: &dyn FsProvider,
    path: PathBuf,
    request: AnalyzerSourceEdits,
    check: impl Fn() -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    if !provider.path_namespace().is_absolute(&request.path)
        || path != request.path
        || !path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
        || request.edits.is_empty()
        || request.edits.len() > MAX_WORKSPACE_PUBLICATION_EDITS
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
    check()?;
    // Ask the actual provider about the original file before opening a
    // writable scope. An absent report path is not permission to create it.
    if let Err(error) = provider.metadata(&path).await {
        return Err(if error.kind() == io::ErrorKind::NotFound {
            stale()
        } else {
            io_failure(error)
        });
    }
    check()?;
    let outcome = match provider.workspace_access(parent, true, MAX_BYTES) {
        Ok(access) => {
            let inventory = access
                .capture(capture(".".into()), MAX_BYTES)
                .map_err(io_failure)?;
            let publication = prepare(inventory, ".".into(), name, request)?;
            check()?;
            access.publish(publication, MAX_BYTES).map_err(io_failure)?
        }
        Err(error) if error.kind() == io::ErrorKind::Unsupported => {
            let inventory = provider
                .capture_workspace(capture(parent.into()))
                .await
                .map_err(io_failure)?;
            if inventory.root != parent {
                return Err(invalid(
                    "the provider returned a different source directory",
                ));
            }
            let publication = prepare(inventory, parent.into(), name, request)?;
            check()?;
            // Once submitted, acknowledge its actual outcome. A cancellation
            // or lost transport response cannot turn a durable edit into a rejection.
            match provider.publish_workspace(publication.clone()).await {
                Ok(outcome) => outcome,
                Err(error) => match provider.lookup_workspace_publication(&publication).await {
                    Ok(Some(outcome)) => outcome,
                    _ => {
                        return Err(failure(
                            "RunMat:CodeAnalyzer:FixPublicationUnconfirmed",
                            format_args!("could not confirm source edit publication: {error}"),
                        ))
                    }
                },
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

fn capture(root: PathBuf) -> WorkspaceCaptureRequest {
    WorkspaceCaptureRequest {
        root,
        excluded_subtrees: Vec::new(),
        max_files: MAX_WORKSPACE_PUBLICATION_EDITS as u32,
        max_bytes: MAX_BYTES,
    }
}

fn prepare(
    snapshot: WorkspaceSnapshot,
    root: PathBuf,
    name: &Path,
    mut request: AnalyzerSourceEdits,
) -> Result<WorkspacePublicationRequest, RuntimeError> {
    if !snapshot.excluded_subtrees.is_empty() {
        return Err(invalid(
            "the provider returned unexpected source exclusions",
        ));
    }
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
    if Digest::sha256(&original.bytes) != request.source_revision {
        return Err(stale());
    }
    let source = std::str::from_utf8(&original.bytes)
        .map_err(|_| invalid("the captured source is not UTF-8"))?;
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
    if final_size > MAX_WORKSPACE_PUBLICATION_BYTES {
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
        excluded_subtrees: Vec::new(),
        expected_revision: snapshot.revision,
        edits: vec![WorkspaceEdit::Write {
            path: name.into(),
            bytes,
        }],
    })
}

#[cfg(test)]
mod tests;
