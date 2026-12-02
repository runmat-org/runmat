//! Immutable files and directories captured with a retained native Graph job.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use runmat_execution::{Digest, JobId, ProgramExecutionAssignment};
use runmat_execution_artifact::{
    cache::{FilesystemObjectStore, MAX_VERIFIED_OBJECT_PART_BYTES},
    ArtifactResult, PrivateArtifactRoot,
};
use runmat_runtime::context::{
    CapturedTaskHookSource, CapturedWorkerAttachments, RuntimeWorkerAttachmentRoot,
    WorkerAttachedFile, WorkerAttachmentInvocation, WorkerTaskHook,
};
use serde::{Deserialize, Serialize};

use runmat_runtime::execution::{
    graph_attachment_hook_role, validate_graph_attachment_name, CapturedGraphAttachment,
    PinnedAttachmentSource, MAX_EXPLICIT_TASK_HOOK_BYTES, MAX_GRAPH_ATTACHMENT_BYTES,
    MAX_GRAPH_ATTACHMENT_ENTRIES, MAX_GRAPH_ATTACHMENT_PATHS,
};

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

#[derive(Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphDataFile {
    name: String,
    listed: bool,
    digest: Digest,
    #[serde(with = "encoded_bytes")]
    bytes: Vec<u8>,
}

#[derive(Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphObjectFile {
    name: String,
    listed: bool,
    digest: Digest,
    size: u64,
    source: PinnedAttachmentSource,
}

mod encoded_bytes {
    use super::MAX_GRAPH_ATTACHMENT_BYTES;
    use base64::{display::Base64Display, engine::general_purpose::STANDARD, Engine as _};
    use serde::{de::Error as _, Deserialize, Deserializer, Serializer};

    // Retained Graph objects are JSON. One base64 atom avoids expanding
    // every byte into a Serde value during untagged manifest decoding.
    pub(super) fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&Base64Display::new(bytes, &STANDARD))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(decoder: D) -> Result<Vec<u8>, D::Error> {
        let text = std::borrow::Cow::<str>::deserialize(decoder)?;
        if text.len() > (MAX_GRAPH_ATTACHMENT_BYTES as usize).div_ceil(3) * 4 {
            return Err(D::Error::custom(
                "explicit Graph file exceeds its encoded byte bound",
            ));
        }
        STANDARD.decode(text.as_bytes()).map_err(D::Error::custom)
    }
}

#[derive(Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphDirectory {
    directory: String,
    listed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<PinnedAttachmentSource>,
}

#[derive(Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
enum GraphAttachment {
    Hook(ExplicitTaskHookFile),
    File(GraphDataFile),
    Object(GraphObjectFile),
    Directory(GraphDirectory),
}

enum AttachmentStagingIntent {
    Graph,
    Script,
    Pool,
}

impl GraphAttachment {
    fn name(&self) -> &str {
        match self {
            Self::Hook(file) => &file.name,
            Self::File(file) => &file.name,
            Self::Object(file) => &file.name,
            Self::Directory(entry) => &entry.directory,
        }
    }

    fn listed(&self) -> bool {
        match self {
            Self::Hook(file) => !file.name.contains('/'),
            Self::File(file) => file.listed,
            Self::Object(file) => file.listed,
            Self::Directory(entry) => entry.listed,
        }
    }

    fn content(&self) -> Option<(Digest, &[u8])> {
        match self {
            Self::Hook(file) => Some((file.digest, file.source.as_bytes())),
            Self::File(file) => Some((file.digest, &file.bytes)),
            Self::Object(_) | Self::Directory(_) => None,
        }
    }

    fn origin(&self) -> Option<&PinnedAttachmentSource> {
        match self {
            Self::Object(file) => Some(&file.source),
            Self::Directory(directory) => directory.source.as_ref(),
            _ => None,
        }
    }
}

impl std::fmt::Debug for GraphAttachment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphAttachment")
            .field("name", &self.name())
            .field("listed", &self.listed())
            .finish_non_exhaustive()
    }
}

/// An exact, bounded attachment manifest. The historical name and hook wire
/// shape remain stable for existing retained hook-only jobs.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExplicitGraphTaskHooks(Vec<GraphAttachment>);

impl ExplicitGraphTaskHooks {
    pub fn new(files: Vec<ExplicitTaskHookFile>) -> Result<Self, String> {
        Self::from_entries(files.into_iter().map(GraphAttachment::Hook).collect())
    }

    pub(crate) fn from_capture(
        files: impl Iterator<Item = CapturedGraphAttachment>,
    ) -> Result<Self, String> {
        Self::from_entries(
            files
                .map(|file| match file {
                    CapturedGraphAttachment::Hook {
                        name,
                        digest,
                        source,
                    } => GraphAttachment::Hook(ExplicitTaskHookFile {
                        name,
                        digest,
                        source,
                    }),
                    CapturedGraphAttachment::File {
                        name,
                        listed,
                        digest,
                        bytes,
                    } => GraphAttachment::File(GraphDataFile {
                        name,
                        listed,
                        digest,
                        bytes,
                    }),
                    CapturedGraphAttachment::StreamedFile {
                        name,
                        listed,
                        digest,
                        size,
                        source,
                    } => GraphAttachment::Object(GraphObjectFile {
                        name,
                        listed,
                        digest,
                        size,
                        source,
                    }),
                    CapturedGraphAttachment::Directory {
                        name,
                        listed,
                        source,
                    } => GraphAttachment::Directory(GraphDirectory {
                        directory: name,
                        listed,
                        source,
                    }),
                })
                .collect(),
        )
    }

    fn from_entries(mut entries: Vec<GraphAttachment>) -> Result<Self, String> {
        entries.sort_unstable_by(|left, right| left.name().cmp(right.name()));
        let captured = Self(entries);
        captured.validate()?;
        Ok(captured)
    }

    pub(crate) fn validate(&self) -> Result<u64, String> {
        if self.0.is_empty()
            || self.0.len() > MAX_GRAPH_ATTACHMENT_ENTRIES
            || self
                .0
                .windows(2)
                .any(|pair| pair[0].name() >= pair[1].name())
        {
            return Err("explicit Graph attachments must be a nonempty canonical set".into());
        }
        let mut files = BTreeMap::new();
        let mut spellings = BTreeMap::new();
        let mut listed = 0;
        let mut total = 0u64;
        let mut inline_bytes = 0u64;
        let mut hook_bytes = 0;
        let mut hook_roles = BTreeSet::new();
        let mut snapshot = None;
        for entry in &self.0 {
            let name = entry.name();
            validate_graph_attachment_name(name)?;
            if matches!(entry, GraphAttachment::Hook(_)) {
                if !hook_roles.insert(role(name)?) {
                    return Err(
                        "explicit Graph attachments contain more than one source for a task hook"
                            .into(),
                    );
                }
            } else if attachment_hook_role(name).is_some()
                && !matches!(entry, GraphAttachment::File(file) if !file.listed)
            {
                return Err("an eligible task hook must have captured source authority".into());
            }
            if files.insert(name, entry).is_some() {
                return Err("explicit Graph attachment destinations overlap".into());
            }
            for end in name
                .match_indices('/')
                .map(|(at, _)| at)
                .chain([name.len()])
            {
                let prefix = &name[..end];
                if spellings
                    .insert(prefix.to_ascii_lowercase(), prefix)
                    .is_some_and(|previous| previous != prefix)
                {
                    return Err("explicit Graph attachment paths differ only in case".into());
                }
            }
            if entry.listed() {
                listed += 1;
            }
            if let Some((digest, bytes)) = entry.content() {
                let length = bytes.len() as u64;
                inline_bytes += length;
                if matches!(entry, GraphAttachment::Hook(_)) {
                    hook_bytes += length;
                }
                if inline_bytes > MAX_GRAPH_ATTACHMENT_BYTES
                    || hook_bytes > MAX_EXPLICIT_TASK_HOOK_BYTES
                {
                    return Err("explicit Graph attachments exceed the retained byte bound".into());
                }
                if Digest::sha256(bytes) != digest {
                    return Err("explicit Graph attachment differs from its captured digest".into());
                }
            }
            let origin = match entry {
                GraphAttachment::Object(file) => {
                    total = total
                        .checked_add(file.size)
                        .ok_or("streamed attachment size overflow")?;
                    Some((&file.source, true))
                }
                GraphAttachment::Directory(directory) => {
                    directory.source.as_ref().map(|source| (source, false))
                }
                _ => None,
            };
            if let Some((source, file)) = origin {
                validate_source(source, file)?;
                if snapshot
                    .replace(source.snapshot.as_str())
                    .is_some_and(|prior| prior != source.snapshot.as_str())
                {
                    return Err("streamed attachment tree mixes pinned snapshots".into());
                }
            }
        }
        if !(1..=MAX_GRAPH_ATTACHMENT_PATHS).contains(&listed) {
            return Err("explicit Graph attachments exceed the selected path bound".into());
        }
        for entry in &self.0 {
            let name = entry.name();
            let mut in_attached_folder = false;
            for (end, _) in name.match_indices('/') {
                if let Some(parent) = files.get(&name[..end]) {
                    if !matches!(parent, GraphAttachment::Directory(_)) {
                        return Err("explicit Graph attachment has a file as its parent".into());
                    }
                    in_attached_folder |= parent.listed();
                }
            }
            if entry.listed() == in_attached_folder {
                return Err(
                    "explicit Graph attachment is either duplicated or outside its selected folder"
                        .into(),
                );
            }
            if !entry.listed() {
                let (parent_name, _) = name
                    .rsplit_once('/')
                    .ok_or("explicit Graph attachment manifest skipped a directory")?;
                let parent = files
                    .get(parent_name)
                    .ok_or("explicit Graph attachment manifest skipped a directory")?;
                if attachment_hook_role(name).is_some()
                    && matches!(entry, GraphAttachment::Hook(_)) != parent.listed()
                {
                    return Err(
                        "only a direct child of an explicitly attached folder can supply a task hook"
                            .into(),
                    );
                }
                match (parent.origin(), entry.origin()) {
                    (None, None) => {}
                    (Some(parent), Some(child))
                        if child
                            .path
                            .rsplit_once('/')
                            .is_some_and(|(path, _)| path == parent.path.as_str()) => {}
                    _ => {
                        return Err(
                            "attachment child provenance differs from its attached directory"
                                .into(),
                        )
                    }
                }
            }
        }
        total
            .checked_add(inline_bytes)
            .ok_or_else(|| "attachment size overflow".into())
    }

    pub(crate) fn has_streamed_entries(&self) -> bool {
        self.0.iter().any(|entry| match entry {
            GraphAttachment::Object(_) => true,
            GraphAttachment::Directory(directory) => directory.source.is_some(),
            _ => false,
        })
    }

    pub(crate) fn direct_resident_bytes(&self) -> u64 {
        self.0
            .iter()
            .filter_map(GraphAttachment::content)
            .map(|(_, bytes)| bytes.len() as u64)
            .sum()
    }

    pub(crate) fn check_streamed_files(&self, store: &FilesystemObjectStore) -> ArtifactResult<()> {
        let mut scratch = None;
        for entry in &self.0 {
            if let GraphAttachment::Object(file) = entry {
                let part = scratch.get_or_insert_with(|| vec![0; MAX_VERIFIED_OBJECT_PART_BYTES]);
                store.copy_verified_exact(
                    file.digest,
                    file.size,
                    part,
                    &mut std::io::sink(),
                    || Ok(()),
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn require_data_only(&self) -> Result<(), String> {
        if self
            .0
            .iter()
            .any(|entry| attachment_hook_role(entry.name()).is_some())
        {
            return Err("pool attachments do not admit task-hook files".into());
        }
        Ok(())
    }

    /// Conservative scratch quote for the portable path/case and ancestor
    /// validation indices. Count every possible prefix, even when shared.
    pub(crate) fn validation_bytes(&self) -> u64 {
        self.0
            .iter()
            .map(|entry| {
                let name = entry.name();
                name.match_indices('/')
                    .map(|(end, _)| end)
                    .chain([name.len()])
                    .map(|end| end as u64 + 128)
                    .sum::<u64>()
                    + 256
            })
            .sum()
    }

    pub(crate) fn capture_identity(&self) -> Result<Digest, String> {
        self.validate()?;
        if self.has_streamed_entries() {
            let mut identity = runmat_execution::DigestStream::new();
            identity.update(b"runmat-pinned-attachment-object-manifest-v1\0");
            serde_json::to_writer(&mut identity, self).map_err(|error| error.to_string())?;
            return Ok(identity.finish());
        }
        let legacy = self
            .0
            .iter()
            .all(|entry| matches!(entry, GraphAttachment::Hook(_)));
        let mut identity = if legacy {
            b"runmat-explicit-graph-hook-capture-v1\0".to_vec()
        } else {
            b"runmat-explicit-graph-attachment-capture-v1\0".to_vec()
        };
        for entry in &self.0 {
            if !legacy {
                identity.push(match entry {
                    GraphAttachment::Hook(_) => 1,
                    GraphAttachment::File(_) => 2,
                    GraphAttachment::Directory(_) => 3,
                    GraphAttachment::Object(_) => {
                        unreachable!("streamed identities use their own domain")
                    }
                });
                identity.push(u8::from(entry.listed()));
            }
            identity.extend(entry.name().as_bytes());
            identity.push(0);
            if let Some((digest, _)) = entry.content() {
                identity.extend(digest.bytes());
            }
        }
        Ok(Digest::sha256(identity))
    }

    pub(crate) fn stage(
        self,
        scratch: &Path,
        attachment_index: usize,
        assignment: ProgramExecutionAssignment,
        job: JobId,
        script: bool,
    ) -> Result<Rc<CapturedWorkerAttachments>, String> {
        let intent = if script {
            AttachmentStagingIntent::Script
        } else {
            AttachmentStagingIntent::Graph
        };
        let invocation = WorkerAttachmentInvocation::new(Some(assignment), Some(job))?;
        self.stage_for_invocation(scratch, attachment_index, invocation, intent, None, || {
            Ok(())
        })
    }

    pub(crate) fn stage_for_pool_attempt(
        self,
        scratch: &Path,
        attachment_index: usize,
        assignment: ProgramExecutionAssignment,
        pool: &runmat_execution::PoolHandle,
        objects: &FilesystemObjectStore,
        checkpoint: impl FnMut() -> ArtifactResult<()>,
    ) -> Result<Rc<CapturedWorkerAttachments>, String> {
        self.require_data_only()?;
        if assignment.backend != runmat_execution::PoolBackend::LocalProcesses
            || assignment.scope_id != pool.scope_id
            || assignment.pool_id != pool.id
            || pool.generation == 0
        {
            return Err("pool attachments differ from the assigned native pool".into());
        }
        let invocation = WorkerAttachmentInvocation::new(Some(assignment), None)?;
        self.stage_for_invocation(
            scratch,
            attachment_index,
            invocation,
            AttachmentStagingIntent::Pool,
            Some(objects),
            checkpoint,
        )
    }

    fn stage_for_invocation(
        self,
        scratch: &Path,
        attachment_index: usize,
        invocation: WorkerAttachmentInvocation,
        intent: AttachmentStagingIntent,
        objects: Option<&FilesystemObjectStore>,
        mut checkpoint: impl FnMut() -> ArtifactResult<()>,
    ) -> Result<Rc<CapturedWorkerAttachments>, String> {
        self.validate()?;
        // Selected Graph units own indices 0..unit_count. The separate next
        // index uses the same parent-owned lifetime and exclusive writer.
        let mut root = PrivateArtifactRoot::in_parent_scratch(scratch, attachment_index)?;
        let mut entries = Vec::with_capacity(self.0.len());
        let mut script_paths = matches!(intent, AttachmentStagingIntent::Script)
            .then(|| Vec::with_capacity(self.0.len()));
        let mut sources = Vec::new();
        let mut folder_hook_names = BTreeMap::new();
        let mut buffer = None;
        for entry in self.0 {
            let name = entry.name();
            let destination = if let GraphAttachment::Object(source) = &entry {
                let objects =
                    objects.ok_or("streamed file lacks its selected native object store")?;
                let part = buffer.get_or_insert_with(|| vec![0; MAX_VERIFIED_OBJECT_PART_BYTES]);
                let path = root.stage_verified_object(
                    name,
                    objects,
                    source.digest,
                    source.size,
                    part,
                    &mut checkpoint,
                )?;
                path.as_path().to_path_buf()
            } else if let Some((digest, bytes)) = entry.content() {
                let path = root.write_verified(name, bytes)?;
                if path.content_digest().bytes() != digest.bytes() {
                    return Err("staged Graph attachment differs from its admitted capture".into());
                }
                path.as_path().to_path_buf()
            } else {
                root.create_verified_directory(name)?
            };
            if let Some(paths) = &mut script_paths {
                paths.push(destination.clone());
            }
            if entry.listed() {
                entries.push(WorkerAttachedFile {
                    logical_name: name.to_owned(),
                    destination,
                });
            }
            if let GraphAttachment::Hook(file) = entry {
                let kind = role(&file.name)?;
                if file.name.contains('/') {
                    folder_hook_names.insert(kind, file.name.clone());
                }
                sources.push(CapturedTaskHookSource {
                    kind,
                    logical_name: file.name,
                    content_digest: file.digest,
                    text: Arc::from(file.source),
                });
            }
        }
        let root = Rc::new(AttachedGraphRoot {
            root,
            entries,
            folder_hook_names,
            script_paths,
        });
        if matches!(
            intent,
            AttachmentStagingIntent::Graph | AttachmentStagingIntent::Script
        ) {
            // Validation proves the complete listed/direct-child tier. No
            // deeper directory or staged path is searched at invocation. A
            // Script keeps its read grant (script_paths) on the same root.
            CapturedWorkerAttachments::from_certified_graph_hook_inventory(
                invocation, root, sources,
            )
        } else {
            CapturedWorkerAttachments::from_host_root(invocation, root)
        }
        .map(Rc::new)
    }
}

fn validate_source(source: &PinnedAttachmentSource, file: bool) -> Result<(), String> {
    if source.snapshot.is_empty()
        || source.snapshot.len() > 160
        || file != source.version.is_some()
        || source
            .version
            .as_deref()
            .is_some_and(|version| version.is_empty() || version.len() > 160)
    {
        return Err("attachment source omits its exact pinned version or snapshot".into());
    }
    let path = source
        .path
        .strip_prefix('/')
        .ok_or("attachment source is not a project path")?;
    validate_graph_attachment_name(path).map_err(str::to_owned)
}

fn role(name: &str) -> Result<WorkerTaskHook, String> {
    attachment_hook_role(name)
        .ok_or_else(|| "Graph task hook must name an exact hook .m file".into())
}

fn attachment_hook_role(name: &str) -> Option<WorkerTaskHook> {
    name.rsplit('/').next().and_then(graph_attachment_hook_role)
}

struct AttachedGraphRoot {
    root: PrivateArtifactRoot,
    entries: Vec<WorkerAttachedFile>,
    folder_hook_names: BTreeMap<WorkerTaskHook, String>,
    script_paths: Option<Vec<PathBuf>>,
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

    fn direct_folder_hook_name(&self, kind: WorkerTaskHook) -> Option<&str> {
        self.folder_hook_names.get(&kind).map(String::as_str)
    }

    #[cfg(all(not(target_arch = "wasm32"), any(unix, windows)))]
    fn script_read_filesystem(
        &self,
        lease: std::sync::Weak<()>,
        cancellation: runmat_execution::cancellation::CancellationToken,
    ) -> std::io::Result<runmat_filesystem::InvocationFilesystem> {
        let paths = self.script_paths.as_ref().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "attachment root was not issued for this Script",
            )
        })?;
        let root = self.root.path();
        let provider = runmat_filesystem::sandbox::SelectedAttachmentReadTree::capture(
            root,
            paths,
            move || lease.strong_count() != 0 && !cancellation.is_cancelled(),
        )?;
        runmat_filesystem::InvocationFilesystem::new(
            Arc::new(provider),
            root.to_owned(),
            false,
            false,
        )
    }
}
