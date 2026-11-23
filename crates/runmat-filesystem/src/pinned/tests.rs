use super::*;
use crate::{
    AtomicCreateResult, DirEntry, FileHandle, FsMetadata, FsProvider, MemoryFsProvider, OpenFlags,
};
use async_trait::async_trait;
use futures::channel::oneshot;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

type OutputVersions = (BTreeMap<PathBuf, String>, BTreeMap<String, Vec<u8>>);

#[cfg(windows)]
#[path = "tests/native_mounts.rs"]
mod native_mounts;

struct Versions {
    live: MemoryFsProvider,
    outputs: Mutex<OutputVersions>,
    range_gate: Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
}

impl Versions {
    fn new() -> Self {
        Self {
            live: MemoryFsProvider::new(),
            outputs: Mutex::default(),
            range_gate: Mutex::default(),
        }
    }
}

#[tokio::test]
async fn output_versions_survive_peer_edits_and_reject_stale_writes_and_deletes() {
    let base = Arc::new(Versions::new());
    let pinned = PinnedFsProvider::new(base.clone(), manifest("v1")).unwrap();
    let path = Path::new("/result.txt");
    pinned.write(path, b"first").await.unwrap();
    pinned.write(path, b"second").await.unwrap();
    base.write(path, b"teammate").await.unwrap();
    assert_eq!(pinned.read(path).await.unwrap(), b"second");
    assert_eq!(pinned.metadata(path).await.unwrap().len(), 6);
    assert!(pinned.write(path, b"overwrite").await.is_err());
    assert!(pinned.remove_file(path).await.is_err());
    assert_eq!(base.read(path).await.unwrap(), b"teammate");
}

#[tokio::test]
async fn buffered_output_handles_use_exact_versions_for_every_flush() {
    use std::io::{Read, Seek, SeekFrom, Write};
    let base = Arc::new(Versions::new());
    let pinned = PinnedFsProvider::new(base.clone(), manifest("v1")).unwrap();
    let path = Path::new("/result.txt");
    let flags = OpenFlags {
        read: true,
        write: true,
        create: true,
        ..Default::default()
    };
    let mut a = pinned.open_async(path, &flags).await.unwrap();
    a.write_all(b"first").unwrap();
    a.flush_async().await.unwrap();
    let mut b = pinned.open_async(path, &flags).await.unwrap();
    a.seek(SeekFrom::End(0)).unwrap();
    a.write_all(b" next").unwrap();
    a.flush_async().await.unwrap();
    b.write_all(b"stale").unwrap();
    assert!(b.flush_async().await.is_err());
    assert_eq!(pinned.read(path).await.unwrap(), b"first next");
    a.seek(SeekFrom::Start(0)).unwrap();
    let mut bytes = vec![];
    a.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, b"first next");
    base.write(path, b"peer").await.unwrap();
    a.write_all(b" more").unwrap();
    assert!(a.flush_async().await.is_err());
    assert_eq!(base.read(path).await.unwrap(), b"peer");
}

#[tokio::test]
async fn owned_outputs_can_be_removed_and_recreated_but_cannot_steal_new_paths() {
    let base = Arc::new(Versions::new());
    let pinned = PinnedFsProvider::new(base.clone(), manifest("v1")).unwrap();
    let path = Path::new("/result.txt");
    pinned.write(path, b"first").await.unwrap();
    pinned.remove_file(path).await.unwrap();
    assert!(pinned.read(path).await.is_err());
    pinned.write(path, b"recreated").await.unwrap();
    pinned.remove_file(path).await.unwrap();
    base.write(path, b"peer").await.unwrap();
    assert!(pinned.write(path, b"overwrite").await.is_err());
    assert_eq!(base.read(path).await.unwrap(), b"peer");
}
#[tokio::test]
async fn atomic_replace_publishes_owned_outputs_without_a_rename() {
    for selection in [
        RunInputSelection::Inline(manifest("v1")),
        RunInputSelection::Snapshot(InputSnapshotReference {
            snapshot_id: PAGED_SNAPSHOT.into(),
        }),
    ] {
        let base = Arc::new(Versions::new());
        let pinned = PinnedFsProvider::from_selection(base.clone(), selection).unwrap();
        let path = Path::new("/evidence.json");
        pinned.atomic_replace(path, b"first").await.unwrap();
        pinned.atomic_replace(path, b"second").await.unwrap();
        assert_eq!(pinned.read(path).await.unwrap(), b"second");
        assert_eq!(base.outputs.lock().unwrap().0.len(), 1);
        assert!(pinned
            .atomic_replace(Path::new("/source.m"), b"input")
            .await
            .is_err());
        assert!(pinned.rename(path, Path::new("/source.m")).await.is_err());
        assert_eq!(pinned.read(path).await.unwrap(), b"second");
        base.write(path, b"peer").await.unwrap();
        assert!(pinned.atomic_replace(path, b"stale").await.is_err());
        assert_eq!(base.read(path).await.unwrap(), b"peer");
    }
}

#[tokio::test]
async fn owned_files_and_directories_move_and_remove_but_inputs_and_peer_files_do_not() {
    let base = Arc::new(MemoryFsProvider::new());
    base.write(Path::new("/source.m"), b"disp(1)\n")
        .await
        .unwrap();
    let pinned = PinnedFsProvider::new(base.clone(), manifest("v1")).unwrap();

    // A staged file renames over nothing, then over an owned file.
    pinned.write(Path::new("/stage.tmp"), b"one").await.unwrap();
    pinned
        .rename(Path::new("/stage.tmp"), Path::new("/result.txt"))
        .await
        .unwrap();
    pinned.write(Path::new("/stage.tmp"), b"two").await.unwrap();
    pinned
        .rename_replace(Path::new("/stage.tmp"), Path::new("/result.txt"))
        .await
        .unwrap();
    assert_eq!(pinned.read(Path::new("/result.txt")).await.unwrap(), b"two");
    assert!(pinned.read(Path::new("/stage.tmp")).await.is_err());
    assert_eq!(base.read(Path::new("/result.txt")).await.unwrap(), b"two");
    assert!(base.metadata(Path::new("/stage.tmp")).await.is_err());

    // Inputs and peer files are never moved, replaced or removed.
    assert!(pinned
        .rename(Path::new("/source.m"), Path::new("/moved.m"))
        .await
        .is_err());
    assert!(pinned
        .rename(Path::new("/result.txt"), Path::new("/source.m"))
        .await
        .is_err());
    base.write(Path::new("/peer.txt"), b"peer").await.unwrap();
    assert!(pinned
        .rename(Path::new("/result.txt"), Path::new("/peer.txt"))
        .await
        .is_err());
    assert_eq!(base.read(Path::new("/peer.txt")).await.unwrap(), b"peer");
    assert_eq!(base.read(Path::new("/result.txt")).await.unwrap(), b"two");

    // An owned tree moves and is removed whole.
    pinned
        .create_dir_all(Path::new("/out/nested"))
        .await
        .unwrap();
    pinned
        .write(Path::new("/out/nested/a.txt"), b"a")
        .await
        .unwrap();
    pinned.write(Path::new("/out/b.txt"), b"b").await.unwrap();
    pinned
        .rename(Path::new("/out"), Path::new("/moved"))
        .await
        .unwrap();
    assert_eq!(
        pinned.read(Path::new("/moved/nested/a.txt")).await.unwrap(),
        b"a"
    );
    assert_eq!(base.read(Path::new("/moved/b.txt")).await.unwrap(), b"b");
    assert!(base.metadata(Path::new("/out")).await.is_err());
    assert!(pinned.remove_dir(Path::new("/moved")).await.is_err());
    pinned.remove_dir_all(Path::new("/moved")).await.unwrap();
    assert!(base.metadata(Path::new("/moved")).await.is_err());

    // A tree holding a peer's file is refused before anything changes.
    pinned.create_dir(Path::new("/shared")).await.unwrap();
    pinned
        .write(Path::new("/shared/mine.txt"), b"m")
        .await
        .unwrap();
    base.write(Path::new("/shared/theirs.txt"), b"t")
        .await
        .unwrap();
    assert!(pinned.remove_dir_all(Path::new("/shared")).await.is_err());
    assert!(pinned
        .rename(Path::new("/shared"), Path::new("/elsewhere"))
        .await
        .is_err());
    assert_eq!(
        base.read(Path::new("/shared/mine.txt")).await.unwrap(),
        b"m"
    );
    assert_eq!(
        base.read(Path::new("/shared/theirs.txt")).await.unwrap(),
        b"t"
    );
    assert!(base.metadata(Path::new("/elsewhere")).await.is_err());

    // Archive extraction stages each entry through a handle, then renames it.
    {
        use std::io::Write;
        let flags = OpenFlags {
            write: true,
            create_new: true,
            ..Default::default()
        };
        let mut partial = pinned
            .open_async(Path::new("/entry.partial"), &flags)
            .await
            .unwrap();
        partial.write_all(b"entry").unwrap();
        partial.sync_all_async().await.unwrap();
    }
    pinned
        .rename(Path::new("/entry.partial"), Path::new("/entry.txt"))
        .await
        .unwrap();
    assert_eq!(base.read(Path::new("/entry.txt")).await.unwrap(), b"entry");
    assert!(base.metadata(Path::new("/entry.partial")).await.is_err());

    // An empty owned directory is removed alone.
    pinned.create_dir(Path::new("/empty")).await.unwrap();
    pinned.remove_dir(Path::new("/empty")).await.unwrap();
    assert!(base.metadata(Path::new("/empty")).await.is_err());
}

#[async_trait(?Send)]
impl FsProvider for Versions {
    fn path_namespace(&self) -> crate::FsPathNamespace {
        self.live.path_namespace()
    }

    fn pinned_input_inventory(&self) -> Option<&dyn PinnedInputInventory> {
        Some(self)
    }

    fn current_dir_override(&self) -> Option<PathBuf> {
        self.live.current_dir_override()
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        self.live.open(path, flags)
    }
    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        {
            let outputs = self.outputs.lock().unwrap();
            if let Some(version) = outputs.0.get(path) {
                return Ok(outputs.1[version].clone());
            }
        }
        self.live.read(path).await
    }
    async fn read_version(
        &self,
        path: &Path,
        version: &str,
        _: u64,
        _: &str,
    ) -> io::Result<Vec<u8>> {
        if let Some(bytes) = self.outputs.lock().unwrap().1.get(version).cloned() {
            return Ok(bytes);
        }
        if path == Path::new("/data/manifest.json") && version == "dataset-v1" {
            return Ok(serde_json::to_vec(&descriptor()).unwrap());
        }
        assert_eq!(path, Path::new("/source.m"));
        if version == "v1" {
            Ok(b"original".to_vec())
        } else {
            Err(io::ErrorKind::NotFound.into())
        }
    }
    async fn read_version_range(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        assert_eq!(
            (path, version, size, snapshot),
            (Path::new("/source.m"), "v1", 8, PAGED_SNAPSHOT)
        );
        let gate = self.range_gate.lock().unwrap().take();
        if let Some((entered, release)) = gate {
            entered.send(()).unwrap();
            release.await.unwrap();
        }
        let offset = offset as usize;
        Ok(b"original"[offset..offset + length].to_vec())
    }
    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        self.live.write(path, data).await?;
        let mut outputs = self.outputs.lock().unwrap();
        let version = uuid::Uuid::new_v4().to_string();
        outputs.0.insert(path.to_owned(), version.clone());
        outputs.1.insert(version, data.to_vec());
        Ok(())
    }
    async fn publish_output(
        &self,
        path: &Path,
        data: &[u8],
        expected: Option<&str>,
    ) -> io::Result<String> {
        let mut outputs = self.outputs.lock().unwrap();
        if outputs.0.get(path).map(String::as_str) != expected {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let version = uuid::Uuid::new_v4().to_string();
        outputs.0.insert(path.to_owned(), version.clone());
        outputs.1.insert(version.clone(), data.to_vec());
        Ok(version)
    }
    async fn remove_output(&self, path: &Path, expected: &str) -> io::Result<()> {
        let mut outputs = self.outputs.lock().unwrap();
        if outputs.0.get(path).map(String::as_str) != Some(expected) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        outputs.0.remove(path);
        Ok(())
    }
    async fn atomic_create_new(&self, path: &Path, data: &[u8]) -> io::Result<AtomicCreateResult> {
        self.live.atomic_create_new(path, data).await
    }
    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        self.live.remove_file(path).await
    }
    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.live.metadata(path).await
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.live.symlink_metadata(path).await
    }
    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        self.live.read_dir(path).await
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.live.canonicalize(path).await
    }
    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.live.create_dir(path).await
    }
    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.live.create_dir_all(path).await
    }
    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.live.remove_dir(path).await
    }
    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.live.remove_dir_all(path).await
    }
    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.live.rename(from, to).await
    }
    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        self.live.set_readonly(path, readonly).await
    }
}

const PAGED_SNAPSHOT: &str = "snap_0123456789abcdef0123456789abcdef";
const BROKEN_SNAPSHOT: &str = "snap_fedcba9876543210fedcba9876543210";
const BULK_FILES: usize = 10_001;

#[async_trait(?Send)]
impl PinnedInputInventory for Versions {
    async fn lookup(&self, snapshot: &str, path: &str) -> io::Result<PinnedInputLookup> {
        let entry = match path {
            "/" | "/bulk" => Some(PinnedEntry {
                path: path.into(),
                content: PinnedContent::Directory {},
            }),
            "/source.m" => manifest("v1").entries.pop(),
            _ => None,
        };
        Ok(PinnedInputLookup {
            snapshot_id: snapshot.into(),
            entry,
        })
    }

    async fn children(
        &self,
        snapshot: &str,
        directory: &str,
        after: Option<&str>,
    ) -> io::Result<PinnedInputPage> {
        assert_eq!(directory, "/bulk");
        let start = after
            .map(|after| {
                after
                    .strip_prefix("/bulk/f")
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
                    + 1
            })
            .unwrap_or_default();
        let end = (start + MAX_PINNED_INPUT_PAGE_ENTRIES).min(BULK_FILES);
        let mut entries: Vec<_> = (start..end)
            .map(|index| PinnedEntry {
                path: format!("/bulk/f{index:05}"),
                content: PinnedContent::File {
                    version_id: "pinned".into(),
                    size: 0,
                },
            })
            .collect();
        if snapshot == BROKEN_SNAPSHOT {
            entries[0].path = "/unrelated/file".into();
        }
        let next = (end < BULK_FILES).then(|| entries.last().unwrap().path.clone());
        Ok(PinnedInputPage {
            snapshot_id: snapshot.into(),
            entries,
            next,
        })
    }
}

// The guard serializes the process-wide provider override for the whole test.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn pinned_snapshot_lists_more_than_inline_limit_without_live_fallback() {
    let base = Arc::new(Versions::new());
    base.write(Path::new("/source.m"), b"new live bytes")
        .await
        .unwrap();
    base.write(Path::new("/later.m"), b"live only")
        .await
        .unwrap();
    let selected = Arc::new(
        PinnedFsProvider::from_snapshot(
            base.clone(),
            InputSnapshotReference {
                snapshot_id: PAGED_SNAPSHOT.into(),
            },
        )
        .unwrap(),
    );
    assert_eq!(
        selected.read(Path::new("/source.m")).await.unwrap(),
        b"original"
    );
    assert_eq!(
        selected
            .metadata(Path::new("/later.m"))
            .await
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
    assert!(selected
        .write(Path::new("/source.m"), b"overwrite")
        .await
        .is_err());
    assert_eq!(
        selected.read_dir(Path::new("/bulk")).await.unwrap().len(),
        BULK_FILES
    );
    let _lock = crate::provider_override_lock();
    let _provider = crate::replace_provider(base.clone());
    let (scope, _) = crate::CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
    let pinned = scope.pinned(selected.clone()).unwrap();
    let (view, path) = pinned
        .run(async {
            let view = crate::SelectedPinnedInputView::capture().unwrap();
            let page = view.children(Path::new("/bulk"), None).await.unwrap();
            assert_eq!(page.entries.len(), MAX_PINNED_INPUT_PAGE_ENTRIES);
            let following = view
                .children(Path::new("/bulk"), page.next.as_deref())
                .await
                .unwrap();
            assert_eq!(following.entries[0].path, "/bulk/f00256");
            let path = PathBuf::from("/source.m");
            let file = view.file(&path).await.unwrap();
            assert_eq!(file.size(), 8);
            assert_eq!(file.metadata().unwrap(), (Path::new("/source.m"), 8));
            assert_eq!(file.read_range(2, 3).await.unwrap(), b"igi");
            assert!(!file.supports_range_into().unwrap());
            let mut destination = [0_u8; 3];
            assert_eq!(
                file.read_range_into(2, &mut destination)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::Unsupported
            );
            assert_eq!(destination, [0; 3]);
            let (mut grant, revoke) = file.range_grant(2..6).unwrap();
            assert_eq!(grant.read_range(2, 3).await.unwrap(), b"igi");
            assert_eq!(
                grant.read_range(5, 2).await.unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            let (entered, provider_entered) = oneshot::channel();
            let (release, provider_release) = oneshot::channel();
            *base.range_gate.lock().unwrap() = Some((entered, provider_release));
            let (pending, ()) = futures::join!(grant.read_range(5, 1), async {
                provider_entered.await.unwrap();
                drop(revoke);
            });
            assert_eq!(pending.unwrap_err().kind(), io::ErrorKind::PermissionDenied);
            assert!(
                release.is_canceled(),
                "revocation dropped the pending provider"
            );
            assert_eq!(
                grant.read_range(2, 1).await.unwrap_err().kind(),
                io::ErrorKind::PermissionDenied
            );
            assert_eq!(
                file.read_range(7, 2).await.unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
            assert!(view.file(Path::new("/later.m")).await.is_err());
            (view, path)
        })
        .await
        .unwrap();
    let file = pinned.run(view.file(&path)).await.unwrap().unwrap();
    let (mut grant, _revoker) = pinned
        .run(async { file.range_grant(2..6) })
        .await
        .unwrap()
        .unwrap();
    assert!(grant.read_range(2, 1).await.is_err());
    assert!(
        file.metadata().is_err(),
        "a retained receipt does not grant metadata access outside its selection"
    );
    assert!(view.file(&path).await.is_err());
    let inline = PinnedFsProvider::new(
        base.clone(),
        InputManifest {
            snapshot_id: "inline".into(),
            entries: (0..=MAX_PINNED_INPUT_PAGE_ENTRIES)
                .map(|index| PinnedEntry {
                    path: format!("/bulk/f{index:05}"),
                    content: PinnedContent::File {
                        version_id: "inline".into(),
                        size: 0,
                    },
                })
                .collect(),
        },
    )
    .unwrap();
    let first = inline
        .explicit_directory_page(Path::new("/bulk"), None)
        .await
        .unwrap();
    assert_eq!(first.entries.len(), MAX_PINNED_INPUT_PAGE_ENTRIES);
    let last = inline
        .explicit_directory_page(Path::new("/bulk"), first.next.as_deref())
        .await
        .unwrap();
    assert_eq!(last.entries[0].path, "/bulk/f00256");
    assert_eq!(last.entries.len(), 1);
    assert!(last.next.is_none());
    let cache = Arc::new(MemoryFsProvider::new());
    assert!(selected
        .mount_readonly_dependency(Path::new("/bulk"), cache.clone())
        .await
        .is_err());
    assert!(selected
        .mount_readonly_dependency(Path::new("/source.m/package"), cache)
        .await
        .is_err());
    let broken = PinnedFsProvider::from_snapshot(
        base,
        InputSnapshotReference {
            snapshot_id: BROKEN_SNAPSHOT.into(),
        },
    )
    .unwrap();
    assert_eq!(
        broken
            .read_dir(Path::new("/bulk"))
            .await
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert!(PinnedFsProvider::from_snapshot(
        Arc::new(MemoryFsProvider::new()),
        InputSnapshotReference {
            snapshot_id: PAGED_SNAPSHOT.into(),
        }
    )
    .is_err());
}

fn descriptor() -> crate::DataManifestDescriptor {
    crate::DataManifestDescriptor {
        schema_version: 1,
        format: "runmat-data".into(),
        dataset_id: "captured-data".into(),
        updated_at: "2026-09-26T00:00:00Z".into(),
        txn_sequence: 3,
    }
}

#[tokio::test]
async fn dataset_metadata_uses_the_captured_version_and_never_the_live_descriptor() {
    let base = Arc::new(Versions::new());
    base.write(Path::new("/data/manifest.json"), b"new live metadata")
        .await
        .unwrap();
    let pinned = PinnedFsProvider::new(
        base,
        InputManifest {
            snapshot_id: "capture".into(),
            entries: vec![PinnedEntry {
                path: "/data/manifest.json".into(),
                content: PinnedContent::File {
                    version_id: "dataset-v1".into(),
                    size: serde_json::to_vec(&descriptor()).unwrap().len() as u64,
                },
            }],
        },
    )
    .unwrap();
    let request = crate::DataManifestRequest {
        path: "/data".into(),
        version: None,
    };
    assert_eq!(
        pinned.data_manifest_descriptor(&request).await.unwrap(),
        descriptor()
    );
    assert!(pinned
        .data_manifest_descriptor(&crate::DataManifestRequest {
            version: Some("newer-version".into()),
            ..request
        })
        .await
        .is_err());
    assert!(pinned
        .data_manifest_descriptor(&crate::DataManifestRequest {
            path: "/unknown".into(),
            version: None
        })
        .await
        .is_err());
}
fn manifest(version: &str) -> InputManifest {
    InputManifest {
        snapshot_id: "capture".into(),
        entries: vec![PinnedEntry {
            path: "/source.m".into(),
            content: PinnedContent::File {
                version_id: version.into(),
                size: 8,
            },
        }],
    }
}

#[tokio::test]
async fn pins_names_and_bytes_while_other_users_edit_and_create_files() {
    let base = Arc::new(Versions::new());
    base.write(Path::new("/source.m"), b"new live bytes")
        .await
        .unwrap();
    base.write(Path::new("/later.m"), b"later").await.unwrap();
    let pinned = PinnedFsProvider::new(base.clone(), manifest("v1")).unwrap();
    assert_eq!(
        pinned.read(Path::new("/source.m")).await.unwrap(),
        b"original"
    );
    assert_eq!(pinned.read_dir(Path::new("/")).await.unwrap().len(), 1);
    assert!(pinned.read(Path::new("/later.m")).await.is_err());
    assert!(pinned
        .write(Path::new("/source.m"), b"overwrite")
        .await
        .is_err());
    assert!(pinned
        .write(Path::new("/later.m"), b"overwrite")
        .await
        .is_err());
    pinned
        .write(Path::new("/result.txt"), b"result")
        .await
        .unwrap();
    assert_eq!(
        pinned.read(Path::new("/result.txt")).await.unwrap(),
        b"result"
    );
    assert_eq!(
        base.read(Path::new("/source.m")).await.unwrap(),
        b"new live bytes"
    );
}
#[tokio::test]
async fn unavailable_version_never_falls_back_to_live_content() {
    let base = Arc::new(Versions::new());
    base.write(Path::new("/source.m"), b"new live bytes")
        .await
        .unwrap();
    let pinned = PinnedFsProvider::new(base, manifest("deleted")).unwrap();
    assert_eq!(
        pinned
            .read(Path::new("/source.m"))
            .await
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
}
#[test]
fn rejects_ambiguous_paths_and_missing_versions() {
    let base = Arc::new(Versions::new());
    let mut bad = manifest("v1");
    bad.entries.push(PinnedEntry {
        path: "source.m".into(),
        ..bad.entries[0].clone()
    });
    assert!(PinnedFsProvider::new(base.clone(), bad).is_err());
    let mut bad = manifest("v1");
    bad.entries[0].path = "../../outside".into();
    assert!(PinnedFsProvider::new(base.clone(), bad).is_err());
    let mut bad = manifest("v1");
    bad.entries[0].content = PinnedContent::File {
        version_id: String::new(),
        size: 8,
    };
    assert!(PinnedFsProvider::new(base, bad).is_err());
}

#[test]
fn wire_contract_requires_file_version_and_rejects_directory_metadata() {
    for invalid in [
        r#"{"path":"/x","content":{"kind":"file","size":8}}"#,
        r#"{"path":"/x","content":{"kind":"directory","versionId":"v1"}}"#,
        r#"{"path":"/x","content":{"kind":"directory","size":8}}"#,
    ] {
        assert!(serde_json::from_str::<PinnedEntry>(invalid).is_err());
    }
    let value = serde_json::to_value(&manifest("v1").entries[0]).unwrap();
    assert_eq!(
        value["content"],
        serde_json::json!({
            "kind": "file", "versionId": "v1", "size": 8,
        })
    );
    let decoded: PinnedEntry = serde_json::from_value(value).unwrap();
    assert!(matches!(
        decoded.content,
        PinnedContent::File { size: 8, .. }
    ));
}

#[tokio::test]
async fn dependency_mounts_are_readonly_and_cannot_shadow_workspace_authority() {
    let base = Arc::new(MemoryFsProvider::new());
    let pinned = PinnedFsProvider::new(base.clone(), manifest("v1")).unwrap();
    let cache = Arc::new(MemoryFsProvider::new());
    cache
        .create_dir_all(Path::new("/packages/lib"))
        .await
        .unwrap();
    cache
        .write(Path::new("/packages/lib/function.m"), b"immutable package")
        .await
        .unwrap();
    pinned
        .mount_readonly_dependency(Path::new("/packages/lib"), cache.clone())
        .await
        .unwrap();
    assert_eq!(
        pinned
            .read(Path::new("/packages/lib/function.m"))
            .await
            .unwrap(),
        b"immutable package"
    );
    assert_eq!(
        pinned
            .read_dir(Path::new("/packages/lib"))
            .await
            .unwrap()
            .len(),
        1
    );
    assert!(pinned
        .metadata(Path::new("/packages/lib/function.m"))
        .await
        .unwrap()
        .is_readonly());
    assert!(pinned
        .write(Path::new("/packages/lib/function.m"), b"overwrite")
        .await
        .is_err());
    assert!(pinned
        .atomic_create_new(Path::new("/packages/lib/new.m"), b"new")
        .await
        .is_err());
    assert!(pinned
        .atomic_create_new(Path::new("/packages"), b"shadow directory")
        .await
        .is_err());
    assert!(pinned
        .remove_file(Path::new("/packages/lib/function.m"))
        .await
        .is_err());
    assert!(pinned
        .mount_readonly_dependency(Path::new("/packages"), Arc::new(MemoryFsProvider::new()))
        .await
        .is_err());
    pinned
        .mount_readonly_dependency(Path::new("/packages/lib/nested"), cache.clone())
        .await
        .unwrap();
    assert!(pinned
        .mount_readonly_dependency(Path::new("/"), cache.clone())
        .await
        .is_err());
    for entry in manifest("v1").entries {
        assert!(pinned
            .mount_readonly_dependency(Path::new(&entry.path), cache.clone())
            .await
            .is_err());
    }
    pinned.write(Path::new("/owned"), b"output").await.unwrap();
    assert!(pinned
        .mount_readonly_dependency(Path::new("/owned"), cache)
        .await
        .is_err());
    assert_eq!(base.read(Path::new("/owned")).await.unwrap(), b"output");
    #[cfg(windows)]
    native_mounts::assert_native_cache_access(&pinned).await;
}

#[test]
fn pinned_paths_keep_the_namespace_of_the_provider_they_pin() {
    // A cloud project's provider is virtual-rooted on every host OS, so its `/x` paths stay
    // absolute through the pinned scope even where the host's native paths are Windows ones.
    let virtual_base: Arc<dyn FsProvider> = Arc::new(MemoryFsProvider::new());
    let pinned = PinnedFsProvider::new(virtual_base.clone(), manifest("v1")).unwrap();
    assert_eq!(pinned.path_namespace(), virtual_base.path_namespace());
    assert_eq!(
        pinned.path_namespace(),
        crate::FsPathNamespace::VirtualRooted
    );

    let native_base: Arc<dyn FsProvider> = Arc::new(crate::NativeFsProvider);
    let pinned = PinnedFsProvider::new(native_base, manifest("v1")).unwrap();
    assert_eq!(pinned.path_namespace(), crate::FsPathNamespace::NativeOs);
}
