//! Explicit top-level hook files captured with a retained native Graph job.
//! A local job attaches immutable text, never a worker search path.
use std::{path::Path, rc::Rc, sync::Arc};

use runmat_execution::{Digest, JobId, ProgramExecutionAssignment};
use runmat_execution_artifact::PrivateArtifactRoot;
use runmat_runtime::context::{
    CapturedTaskHookSource, CapturedWorkerAttachments, RuntimeWorkerAttachmentRoot,
    WorkerAttachedFile, WorkerAttachmentInvocation, WorkerTaskHook,
};
use serde::{Deserialize, Serialize};

use runmat_runtime::execution::MAX_EXPLICIT_TASK_HOOK_BYTES;

#[derive(Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExplicitTaskHookFile {
    pub name: String,
    pub digest: Digest,
    pub source: String,
}

impl std::fmt::Debug for ExplicitTaskHookFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExplicitTaskHookFile")
            .field("name", &self.name)
            .field("digest", &self.digest)
            .finish_non_exhaustive()
    }
}

/// An exact, bounded source-only subset of AttachedFiles. The capturing host
/// must already have resolved the applicable attached tier before submission.
/// This value authorizes staging the specified files, not executing them.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExplicitGraphTaskHooks(Vec<ExplicitTaskHookFile>);

impl ExplicitGraphTaskHooks {
    pub fn new(mut files: Vec<ExplicitTaskHookFile>) -> Result<Self, String> {
        files.sort_unstable_by(|left, right| left.name.cmp(&right.name));
        let captured = Self(files);
        captured.validate()?;
        Ok(captured)
    }

    pub(crate) fn contains(&self, kind: WorkerTaskHook) -> bool {
        self.0.iter().any(|file| file.name == kind.file_name())
    }

    pub(crate) fn validate(&self) -> Result<u64, String> {
        if self.0.is_empty()
            || self.0.len() > 2
            || self.0.windows(2).any(|pair| pair[0].name >= pair[1].name)
        {
            return Err(
                "explicit Graph hook files must be a nonempty canonical attachment set".into(),
            );
        }
        self.0.iter().try_fold(0u64, |total, file| {
            role(&file.name)?;
            let total = total
                .checked_add(u64::try_from(file.source.len()).map_err(|error| error.to_string())?)
                .filter(|bytes| *bytes <= MAX_EXPLICIT_TASK_HOOK_BYTES)
                .ok_or("explicit Graph hook files exceed the captured-source limit")?;
            if Digest::sha256(file.source.as_bytes()) != file.digest {
                return Err("explicit Graph hook file differs from its captured digest".into());
            }
            Ok(total)
        })
    }

    pub(super) fn capture_identity(&self) -> Result<Digest, String> {
        self.validate()?;
        let mut identity = b"runmat-explicit-graph-hook-capture-v1\0".to_vec();
        for file in &self.0 {
            identity.extend(file.name.as_bytes());
            identity.push(0);
            identity.extend(file.digest.bytes());
        }
        Ok(Digest::sha256(identity))
    }

    pub(crate) fn stage(
        self,
        scratch: &Path,
        attachment_index: usize,
        assignment: ProgramExecutionAssignment,
        job: JobId,
    ) -> Result<Rc<CapturedWorkerAttachments>, String> {
        self.validate()?;
        let invocation = WorkerAttachmentInvocation::new(Some(assignment), Some(job))?;
        // Selected Graph units own indices 0..unit_count. The separate next
        // index uses the same parent-owned lifetime and exclusive writer.
        let mut root = PrivateArtifactRoot::in_parent_scratch(scratch, attachment_index)?;
        let mut entries = Vec::with_capacity(self.0.len());
        let mut sources = Vec::with_capacity(self.0.len());
        for file in self.0 {
            let path = root.write_verified(&file.name, file.source.as_bytes())?;
            if path.content_digest().bytes() != file.digest.bytes() {
                return Err("staged task hook differs from its admitted capture".into());
            }
            entries.push(WorkerAttachedFile {
                logical_name: file.name.clone(),
                destination: path.as_path().to_path_buf(),
            });
            sources.push(CapturedTaskHookSource {
                kind: role(&file.name)?,
                logical_name: file.name,
                content_digest: file.digest,
                text: Arc::from(file.source),
            });
        }
        CapturedWorkerAttachments::from_host_root_with_task_hooks(
            invocation,
            Rc::new(AttachedGraphRoot { root, entries }),
            sources,
        )
        .map(Rc::new)
    }
}

fn role(name: &str) -> Result<WorkerTaskHook, String> {
    [WorkerTaskHook::Startup, WorkerTaskHook::Finish]
        .into_iter()
        .find(|role| role.file_name() == name)
        .ok_or_else(|| {
            "Graph task attachment must be an explicit top-level task hook .m file".into()
        })
}

struct AttachedGraphRoot {
    root: PrivateArtifactRoot,
    entries: Vec<WorkerAttachedFile>,
}

impl std::fmt::Debug for AttachedGraphRoot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttachedGraphRoot")
            .field("files", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl RuntimeWorkerAttachmentRoot for AttachedGraphRoot {
    fn root(&self) -> &Path {
        self.root.path()
    }

    fn top_level_entries(&self) -> &[WorkerAttachedFile] {
        &self.entries
    }
}
