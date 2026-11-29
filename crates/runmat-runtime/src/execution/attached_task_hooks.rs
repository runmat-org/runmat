//! Capture explicit Graph attachments from the submitting command's pinned project.

use std::{
    collections::BTreeSet,
    future::{poll_fn, Future},
    io,
    path::{Path, PathBuf},
    task::Poll,
};

use crate::context::{
    host_allocation::require_unbounded_workspace, RuntimeContext, WorkerTaskHook,
};
use runmat_execution::{cancellation::CancellationToken, Digest, JobHandle};
use runmat_filesystem::{pinned::PinnedContent, SelectedPinnedInputView};

use super::{
    admit_execution_supervisor_with, AdmittedExecutionSupervisor, DeferredCall, DurableJobOptions,
    ExecutionServiceError, RootedValueLease,
};

pub struct CapturedExplicitGraphAttachments {
    files: Vec<CapturedGraphAttachment>,
    original: CancellationToken,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedAttachmentSource {
    pub snapshot: String,
    pub path: String,
    pub version: Option<String>,
}

pub enum CapturedGraphAttachment {
    Hook {
        name: String,
        digest: Digest,
        source: String,
    },
    File {
        name: String,
        listed: bool,
        digest: Digest,
        bytes: Vec<u8>,
    },
    StreamedFile {
        name: String,
        listed: bool,
        digest: Digest,
        size: u64,
        source: PinnedAttachmentSource,
    },
    Directory {
        name: String,
        listed: bool,
        source: Option<PinnedAttachmentSource>,
    },
}

/// The selected execution host owns the destination and its lifetime.
/// Runtime supplies only bytes read from the original pinned source.
pub trait AttachmentObjectSink {
    fn total_byte_bound(&self) -> u64;
    fn begin(
        &self,
        size: u64,
    ) -> Result<Box<dyn AttachmentObjectWriter + '_>, ExecutionServiceError>;
}

pub trait AttachmentObjectWriter {
    fn write_part(&mut self, bytes: &[u8]) -> Result<(), ExecutionServiceError>;
    fn finish(
        self: Box<Self>,
        checkpoint: &mut dyn FnMut() -> Result<(), ExecutionServiceError>,
    ) -> Result<Digest, ExecutionServiceError>;
}

pub const MAX_EXPLICIT_TASK_HOOK_BYTES: u64 = 1024 * 1024;
pub const MAX_GRAPH_ATTACHMENT_BYTES: u64 = 4 * 1024 * 1024;
pub const MAX_GRAPH_ATTACHMENT_PATH_BYTES: usize = 4096;
pub const MAX_GRAPH_ATTACHMENT_PATHS: usize = 64;
pub const MAX_GRAPH_ATTACHMENT_ENTRIES: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AttachmentPlacement {
    Listed,
    DirectChild,
    Descendant,
}

mod paths;
pub use paths::{pinned_attachment_paths, AttachmentCaller};

/// Capture immutable attachments before submitting the same retained job as the callable.
pub fn submit_job_with_attachment_inputs_in_context(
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
        let files =
            CapturedExplicitGraphAttachments::capture(runtime, original, paths, true, None).await?;
        runtime
            .execution()
            .submit_job_with_captured_attachments(call, options, files)
    })
}

impl CapturedExplicitGraphAttachments {
    pub fn into_sources(
        self,
    ) -> (
        CancellationToken,
        impl Iterator<Item = CapturedGraphAttachment>,
    ) {
        (self.original, self.files.into_iter())
    }

    /// Capture the pinned attachments of a retained Script job. Its listed
    /// taskStartup/taskFinish files become task hooks, as for a function job.
    pub async fn capture_script_job(
        runtime: &RuntimeContext,
        original: CancellationToken,
        paths: Vec<PathBuf>,
    ) -> Result<Self, ExecutionServiceError> {
        Self::capture(runtime, original, paths, true, None).await
    }

    /// Capture ordinary data by immutable ranges. Hosts without that exact
    /// provider/stager pair must refuse rather than fall back to a full read.
    pub async fn capture_streamed_data(
        runtime: &RuntimeContext,
        original: CancellationToken,
        paths: Vec<PathBuf>,
        sink: &dyn AttachmentObjectSink,
    ) -> Result<Self, ExecutionServiceError> {
        Self::capture(runtime, original, paths, false, Some(sink)).await
    }

    async fn capture(
        runtime: &RuntimeContext,
        original: CancellationToken,
        paths: Vec<PathBuf>,
        admits_hooks: bool,
        sink: Option<&dyn AttachmentObjectSink>,
    ) -> Result<Self, ExecutionServiceError> {
        const LIMITATION: &str =
            "attaching files requires unbounded capture of pinned project inputs";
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
        if !(1..=MAX_GRAPH_ATTACHMENT_PATHS).contains(&paths.len()) {
            return Err(refused("too many explicit attachment paths"));
        }
        let argument_names = paths
            .iter()
            .map(|path| attachment_name(path).map(str::to_owned))
            .collect::<Result<Vec<_>, _>>()?;
        let input =
            SelectedPinnedInputView::capture().map_err(|cause| refused(&cause.to_string()))?;
        let mut pending = Vec::with_capacity(paths.len());
        for (path, name) in paths.iter().zip(argument_names) {
            let entry = checked(&original, &check, input.entry(path)).await?;
            pending.push((entry, name, AttachmentPlacement::Listed));
        }
        let mut files = Vec::with_capacity(paths.len());
        let mut names = BTreeSet::new();
        let mut remaining = sink.map_or(MAX_GRAPH_ATTACHMENT_BYTES, |sink| sink.total_byte_bound());
        let mut hook_remaining = MAX_EXPLICIT_TASK_HOOK_BYTES;
        while let Some((entry, name, placement)) = pending.pop() {
            check()?;
            let reserved = graph_attachment_hook_role(
                name.rsplit('/').next().expect("validated attachment name"),
            );
            if reserved.is_some() && !admits_hooks {
                return Err(refused("task hook sources require a retained function job"));
            }
            if reserved.is_some() && !matches!(&entry.content, PinnedContent::File { .. }) {
                return Err(refused("a task hook name must name a file"));
            }
            let listed = placement == AttachmentPlacement::Listed;
            // Only entries put directly on the worker path contribute hook
            // candidates. A subfolder is captured as data, not searched.
            let role = if placement == AttachmentPlacement::Descendant {
                None
            } else {
                reserved
            };
            let name = match (listed, role) {
                (true, Some(role)) => role.file_name().to_owned(),
                _ => name,
            };
            if !names.insert(name.to_ascii_lowercase()) {
                return Err(refused("attachment destinations overlap"));
            }
            let path = Path::new(&entry.path);
            match entry.content {
                PinnedContent::Directory {} => {
                    let page = checked(&original, &check, input.children(path, None)).await?;
                    if page.next.is_some()
                        || page.entries.len() + files.len() + pending.len() + 1
                            > MAX_GRAPH_ATTACHMENT_ENTRIES
                    {
                        return Err(refused("pinned attachment tree exceeds the entry bound"));
                    }
                    let source = sink.map(|_| PinnedAttachmentSource {
                        snapshot: page.snapshot_id,
                        path: entry.path.clone(),
                        version: None,
                    });
                    for child in page.entries {
                        let base = child
                            .path
                            .rsplit('/')
                            .next()
                            .ok_or_else(|| refused("invalid pinned child name"))?;
                        let logical = format!("{name}/{base}");
                        validate_graph_attachment_name(&logical).map_err(refused)?;
                        let placement = if listed {
                            AttachmentPlacement::DirectChild
                        } else {
                            AttachmentPlacement::Descendant
                        };
                        pending.push((child, logical, placement));
                    }
                    files.push(CapturedGraphAttachment::Directory {
                        name,
                        listed,
                        source,
                    });
                }
                PinnedContent::File { size, version_id } => {
                    let limit = if role.is_some() {
                        remaining.min(hook_remaining)
                    } else {
                        remaining
                    };
                    if size > limit {
                        return Err(refused("pinned attachments exceed the retained byte bound"));
                    }
                    remaining -= size;
                    if let Some(sink) = sink.filter(|_| role.is_none()) {
                        let file = checked(&original, &check, input.file(path)).await?;
                        let identity = file
                            .identity()
                            .map_err(|cause| refused(&cause.to_string()))?;
                        if identity.path != path
                            || identity.size != size
                            || identity.version != version_id.as_str()
                        {
                            return Err(refused(
                                "pinned attachment identity changed during capture",
                            ));
                        }
                        let source = PinnedAttachmentSource {
                            snapshot: identity.snapshot.to_owned(),
                            path: entry.path.clone(),
                            version: Some(version_id),
                        };
                        let mut writer = sink.begin(size)?;
                        let mut offset = 0;
                        while offset < size {
                            let bytes = (size - offset).min(
                                runmat_filesystem::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES as u64,
                            ) as usize;
                            let part =
                                checked(&original, &check, file.read_range(offset, bytes)).await?;
                            writer.write_part(&part)?;
                            offset += bytes as u64;
                        }
                        let digest = writer.finish(&mut || {
                            check()?;
                            let _ = file
                                .identity()
                                .map_err(|cause| refused(&cause.to_string()))?;
                            Ok(())
                        })?;
                        files.push(CapturedGraphAttachment::StreamedFile {
                            name,
                            listed,
                            digest,
                            size,
                            source,
                        });
                        continue;
                    }
                    let bytes = checked(&original, &check, input.read(path, limit)).await?;
                    if bytes.len() as u64 != size {
                        return Err(refused("pinned attachment size changed during capture"));
                    }
                    let digest = Digest::sha256(&bytes);
                    if role.is_some() {
                        hook_remaining -= size;
                        let text = String::from_utf8(bytes)
                            .map_err(|_| refused("task hook source is not UTF-8"))?;
                        files.push(CapturedGraphAttachment::Hook {
                            name,
                            digest,
                            source: text,
                        });
                    } else {
                        files.push(CapturedGraphAttachment::File {
                            name,
                            listed,
                            digest,
                            bytes,
                        });
                    }
                }
            }
        }
        check()?;
        let _ = input
            .input_generation()
            .map_err(|cause| refused(&cause.to_string()))?;
        Ok(Self { files, original })
    }
}

async fn checked<T>(
    original: &CancellationToken,
    check: impl Fn() -> Result<(), ExecutionServiceError>,
    work: impl Future<Output = io::Result<T>>,
) -> Result<T, ExecutionServiceError> {
    let mut work = std::pin::pin!(work);
    let mut cancelled = std::pin::pin!(original.cancelled());
    poll_fn(|cx| {
        check()?;
        if cancelled.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(ExecutionServiceError::Cancelled));
        }
        let outcome = work.as_mut().poll(cx);
        check()?;
        outcome.map(|result| result.map_err(|cause| refused(&cause.to_string())))
    })
    .await
}

fn attachment_name(path: &Path) -> Result<&str, ExecutionServiceError> {
    let raw = path
        .to_str()
        .ok_or_else(|| refused("attachment path is not UTF-8"))?;
    let name = raw.strip_prefix('/').unwrap_or(raw);
    let name = name.strip_prefix("./").unwrap_or(name);
    let name = name.strip_suffix('/').unwrap_or(name);
    validate_graph_attachment_name(name).map_err(refused)?;
    Ok(name)
}

/// Portable names for the authenticated Graph materializer. Avoid aliases on
/// case-insensitive filesystems and Windows devices/streams, independent of OS.
pub fn validate_graph_attachment_name(name: &str) -> Result<(), &'static str> {
    if name.is_empty()
        || name.len() > MAX_GRAPH_ATTACHMENT_PATH_BYTES
        || !name.is_ascii()
        || name.split('/').count() > 32
        || name
            .bytes()
            .any(|byte| byte.is_ascii_control() || b"\\:\"<>|?*".contains(&byte))
        || name.split('/').any(|part| {
            let base = part
                .split('.')
                .next()
                .unwrap_or("")
                .trim_end_matches(' ')
                .to_ascii_uppercase();
            part.is_empty()
                || part.ends_with(['.', ' '])
                || part.len() > 255
                || matches!(
                    base.as_str(),
                    "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
                )
                || (base.len() == 4
                    && (base.starts_with("COM") || base.starts_with("LPT"))
                    && base.as_bytes()[3].is_ascii_digit())
        })
    {
        return Err("attachment path must be a normalized portable project path");
    }
    Ok(())
}

pub fn graph_attachment_hook_role(name: &str) -> Option<WorkerTaskHook> {
    [WorkerTaskHook::Startup, WorkerTaskHook::Finish]
        .into_iter()
        .find(|kind| kind.file_name() == name)
}

fn refused(reason: &str) -> ExecutionServiceError {
    ExecutionServiceError::Failed(format!("batch AttachedFiles: {reason}"))
}
