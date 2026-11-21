//! Authenticated Artifact facade over ProcessHost's domain-neutral private
//! byte owner. Logical-object admission and package digests stay here.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use crate::{
    cache::FilesystemObjectStore, ArtifactResult, LogicalObject, ObjectDescriptor, ObjectNamespace,
};
use runmat_execution::Digest;
use runmat_package::ContentDigest;
use runmat_process_host::private_bytes::{make_private, PrivateByteLease};

pub use runmat_process_host::private_bytes::{
    PrivateByteLease as PrivateArtifactLease, SELECTED_GRAPH_ATTEMPT_SCRATCH_PREFIX,
};

/// Private paths are issued only after one exact admitted write. This owner
/// indexes logical artifact members; the lower lease owns their byte lifetime.
pub struct PrivateArtifactRoot {
    root: PrivateByteLease,
    written: BTreeMap<String, PrivateArtifactPath>,
}

#[derive(Clone)]
pub struct PrivateArtifactPath {
    _root: PrivateByteLease,
    path: PathBuf,
    content_digest: ContentDigest,
}

impl PrivateArtifactPath {
    pub fn as_path(&self) -> &Path {
        &self.path
    }

    /// Authenticated digest at issuance, never reopened from ambient paths.
    pub fn content_digest(&self) -> &ContentDigest {
        &self.content_digest
    }
}

impl PrivateArtifactRoot {
    pub fn new(prefix: &str) -> Result<Self, String> {
        Ok(Self {
            root: PrivateByteLease::new_private(prefix)?,
            written: BTreeMap::new(),
        })
    }

    /// Exclusive unit directory under an already-private parent attempt root.
    pub fn in_parent_scratch(parent: &Path, unit_index: usize) -> Result<Self, String> {
        Ok(Self {
            root: PrivateByteLease::in_parent_scratch(parent, unit_index)?,
            written: BTreeMap::new(),
        })
    }

    pub fn path(&self) -> &Path {
        self.root.path()
    }

    pub fn lease(&self) -> PrivateArtifactLease {
        self.root.clone()
    }

    pub fn write_object(&mut self, object: &LogicalObject) -> Result<PrivateArtifactPath, String> {
        object.validate().map_err(|error| error.to_string())?;
        if !matches!(
            object.descriptor.namespace,
            ObjectNamespace::ProgramSource | ObjectNamespace::ForeignArtifact
        ) {
            return Err("private artifact root accepts only source or foreign objects".into());
        }
        self.write_once(&object.descriptor.logical_name, &object.bytes)
    }

    /// The caller has already authenticated the typed native/MEX/Java bundle;
    /// this method validates its logical path and supplies private storage.
    pub fn write_verified(
        &mut self,
        relative: &str,
        bytes: &[u8],
    ) -> Result<PrivateArtifactPath, String> {
        ObjectDescriptor::new(
            ObjectNamespace::ForeignArtifact,
            relative,
            "application/octet-stream",
            bytes,
        )
        .map_err(|error| error.to_string())?;
        self.write_once(relative, bytes)
    }

    /// Materialize one verified content object with fixed-size caller scratch.
    /// A failed stream never issues a path or publishes an incomplete leaf.
    pub fn stage_verified_object(
        &mut self,
        relative: &str,
        store: &FilesystemObjectStore,
        digest: Digest,
        size: u64,
        scratch: &mut [u8],
        mut checkpoint: impl FnMut() -> ArtifactResult<()>,
    ) -> Result<PrivateArtifactPath, String> {
        crate::object::validate_logical_name(relative).map_err(|error| error.to_string())?;
        let target = self.prepare_target(relative)?;
        let parent = target.parent().expect("prepared private artifact parent");
        let mut staged = tempfile::NamedTempFile::new_in(parent)
            .map_err(|error| format!("create unpublished private artifact: {error}"))?;
        store
            .copy_verified_exact(digest, size, scratch, staged.as_file_mut(), &mut checkpoint)
            .map_err(|error| error.to_string())?;
        staged
            .as_file()
            .sync_all()
            .map_err(|error| format!("sync verified private artifact {relative:?}: {error}"))?;
        checkpoint().map_err(|error| error.to_string())?;
        let file = staged.persist_noclobber(&target).map_err(|error| {
            format!(
                "publish verified private artifact {relative:?}: {}",
                error.error
            )
        })?;
        self.seal(
            relative,
            target,
            &file,
            ContentDigest::from_sha256(*digest.bytes()),
        )
    }

    pub fn admitted_path(&self, path: &Path) -> Option<&PrivateArtifactPath> {
        let relative = path
            .strip_prefix(self.root.path())
            .ok()?
            .to_str()?
            .replace('\\', "/");
        self.written
            .get(&relative)
            .filter(|issued| issued.as_path() == path)
    }

    /// Materialize an authenticated directory entry, including empty folders,
    /// inside the same fresh private root as the verified file objects.
    pub fn create_verified_directory(&mut self, relative: &str) -> Result<PathBuf, String> {
        crate::object::validate_logical_name(relative).map_err(|error| error.to_string())?;
        let target = self.root.path().join(relative);
        let parent = target.parent().ok_or("private directory has no parent")?;
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create private artifact directory ancestors: {error}"))?;
        make_private(parent)?;
        std::fs::create_dir(&target)
            .map_err(|error| format!("create verified private directory: {error}"))?;
        make_private(&target)?;
        Ok(target)
    }

    fn prepare_target(&self, relative: &str) -> Result<PathBuf, String> {
        if self.written.contains_key(relative) {
            return Err(format!("private artifact path {relative:?} is duplicated"));
        }
        let target = self.root.path().join(relative);
        let parent = target
            .parent()
            .ok_or_else(|| "private artifact has no parent directory".to_owned())?;
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create private artifact directory: {error}"))?;
        make_private(parent)?;
        Ok(target)
    }

    fn write_once(&mut self, relative: &str, bytes: &[u8]) -> Result<PrivateArtifactPath, String> {
        let target = self.prepare_target(relative)?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options
            .open(&target)
            .map_err(|error| format!("create private artifact {relative:?}: {error}"))?;
        file.write_all(bytes)
            .and_then(|_| file.sync_all())
            .map_err(|error| format!("write private artifact {relative:?}: {error}"))?;
        self.seal(relative, target, &file, ContentDigest::sha256(bytes))
    }

    fn seal(
        &mut self,
        relative: &str,
        target: PathBuf,
        file: &std::fs::File,
        content_digest: ContentDigest,
    ) -> Result<PrivateArtifactPath, String> {
        let mut permissions = file
            .metadata()
            .map_err(|error| format!("inspect private artifact {relative:?}: {error}"))?
            .permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&target, permissions)
            .map_err(|error| format!("seal private artifact {relative:?}: {error}"))?;
        let issued = PrivateArtifactPath {
            _root: self.root.clone(),
            path: target,
            content_digest,
        };
        self.written.insert(relative.to_owned(), issued.clone());
        Ok(issued)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};

    #[test]
    fn private_root_writes_only_exact_distinct_logical_bytes() {
        let mut root = PrivateArtifactRoot::new("runmat-foreign-root-test-").unwrap();
        let object = LogicalObject::new(
            ObjectNamespace::ForeignArtifact,
            "native/unit/library.bin",
            "application/octet-stream",
            b"exact library".to_vec(),
        )
        .unwrap();
        let path = root.write_object(&object).unwrap();
        assert_eq!(std::fs::read(path.as_path()).unwrap(), object.bytes);
        assert_eq!(path.content_digest(), &ContentDigest::sha256(&object.bytes));
        assert!(path.as_path().metadata().unwrap().permissions().readonly());
        assert!(root.write_object(&object).is_err());
        let mut changed = object;
        changed.bytes.push(b'!');
        assert!(root.write_object(&changed).is_err());
        assert!(root.write_verified("../escape", b"not admitted").is_err());
        assert!(path.as_path().exists());
        assert!(root.admitted_path(path.as_path()).is_some());
        let retained = path.clone();
        drop(root);
        assert!(retained.as_path().exists());
        let location = retained.as_path().to_path_buf();
        drop(path);
        drop(retained);
        assert!(!location.exists());
    }

    #[test]
    fn streamed_store_materializes_large_exact_bytes_and_keeps_failed_leaves_private() {
        use crate::cache::MAX_VERIFIED_OBJECT_PART_BYTES as PART;
        use runmat_execution::DigestStream;
        let source = tempfile::tempdir().unwrap();
        let store =
            FilesystemObjectStore::open(source.path().join("objects"), 8 * 1024 * 1024).unwrap();
        let size = (PART * 21) as u64; // larger than the old inline attachment envelope
        let mut scratch = vec![0; PART];
        let mut expected = DigestStream::new();
        let mut pending = store.begin_verified_write(size).unwrap();
        for part in 1..=21 {
            scratch.fill(part);
            expected.update(&scratch);
            pending.write_part(&scratch).unwrap();
        }
        let digest = pending.finish(&mut scratch, || Ok(())).unwrap();
        assert_eq!(digest, expected.finish());
        let mut attempt = PrivateArtifactRoot::new("runmat-streamed-attempt-test-").unwrap();
        let staged = attempt
            .stage_verified_object(
                "nested/asset.bin",
                &store,
                digest,
                size,
                &mut scratch,
                || Ok(()),
            )
            .unwrap();
        assert_eq!(staged.content_digest().bytes(), digest.bytes());
        assert_eq!(std::fs::metadata(staged.as_path()).unwrap().len(), size);
        let mut reopened = std::fs::File::open(staged.as_path()).unwrap();
        reopened.seek(SeekFrom::End(-1)).unwrap();
        let mut last = [0];
        reopened.read_exact(&mut last).unwrap();
        assert_eq!(last, [21]);

        let mut polls = 0;
        let result = attempt.stage_verified_object(
            "cancelled.bin",
            &store,
            digest,
            size,
            &mut scratch,
            || {
                polls += 1;
                if polls == 3 {
                    return Err(crate::ArtifactError::Io(std::io::Error::from(
                        std::io::ErrorKind::Interrupted,
                    )));
                }
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(!attempt.path().join("cancelled.bin").exists());
        assert!(attempt
            .stage_verified_object(
                "wrong-size.bin",
                &store,
                digest,
                size - 1,
                &mut scratch,
                || Ok(())
            )
            .is_err());
        assert!(!attempt.path().join("wrong-size.bin").exists());
    }

    #[test]
    fn parent_owned_unit_paths_survive_child_views_until_parent_retires() {
        let parent = tempfile::Builder::new()
            .prefix(SELECTED_GRAPH_ATTEMPT_SCRATCH_PREFIX)
            .tempdir()
            .unwrap();
        make_private(parent.path()).unwrap();
        let mut first = PrivateArtifactRoot::in_parent_scratch(parent.path(), 0).unwrap();
        let private = first
            .write_verified("native/library.bin", b"owned bytes")
            .unwrap();
        let path = private.as_path().to_path_buf();
        assert!(PrivateArtifactRoot::in_parent_scratch(parent.path(), 0).is_err());
        assert!(PrivateArtifactRoot::in_parent_scratch(parent.path(), 1).is_ok());
        drop(private);
        drop(first);
        assert_eq!(std::fs::read(&path).unwrap(), b"owned bytes");
        drop(parent);
        assert!(!path.exists());
    }
}
