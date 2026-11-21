//! Pause the existing immutable range channel, never an ambient file read.
use runmat_filesystem::{
    DirEntry, FileHandle, FsMetadata, FsPathNamespace, FsProvider, MemoryFsProvider, OpenFlags,
};
use std::{
    future::Future,
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{Barrier, Semaphore};

pub(super) struct RangeProvider {
    pub(super) base: Arc<MemoryFsProvider>,
    pub(super) pause: Mutex<Option<Arc<WorkerRanges>>>,
}

pub(super) struct WorkerRanges {
    entered: Barrier,
    resume: Semaphore,
    files: Mutex<[Option<PathBuf>; 2]>,
}

impl WorkerRanges {
    fn two_workers() -> Arc<Self> {
        Arc::new(Self {
            entered: Barrier::new(3),
            resume: Semaphore::new(0),
            files: Mutex::new([None, None]),
        })
    }
}

pub(super) async fn during_worker_reads<W: Future, A: Future>(
    ranges: &RangeProvider,
    label: &str,
    first_wave: [&str; 2],
    work: W,
    action: A,
) -> (W::Output, A::Output) {
    let paused = WorkerRanges::two_workers();
    *ranges.pause.lock().unwrap() = Some(paused.clone());
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(work, async {
            // Both real processes requested their first immutable input part.
            paused.entered.wait().await;
            let output = action.await;
            paused.resume.add_permits(2);
            output
        })
    })
    .await
    .unwrap_or_else(|error| {
        panic!("{label}: both workers must request immutable input and settle: {error}")
    });
    let mut observed = std::mem::take(&mut *paused.files.lock().unwrap())
        .map(|file| file.expect("first worker range"));
    let mut expected = first_wave.map(PathBuf::from);
    observed.sort_unstable();
    expected.sort_unstable();
    assert_eq!(observed, expected, "{label}: first worker wave");
    *ranges.pause.lock().unwrap() = None;
    result
}

#[async_trait::async_trait(?Send)]
impl FsProvider for RangeProvider {
    fn path_namespace(&self) -> FsPathNamespace {
        self.base.path_namespace()
    }
    fn current_dir_override(&self) -> Option<PathBuf> {
        self.base.current_dir_override()
    }

    // The parent reads its footer through this exact sync backing port. The
    // two OS workers request ranges through the distinct async origin port.
    fn supports_version_range_into(&self) -> bool {
        true
    }
    fn read_version_range_into(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        destination: &mut [u8],
    ) -> io::Result<()> {
        self.base
            .read_version_range_into(path, version, size, snapshot, offset, destination)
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
        let pause = self.pause.lock().unwrap().clone();
        if let Some(pause) = pause {
            let first = {
                let mut files = pause.files.lock().unwrap();
                if let Some(slot) = files.iter_mut().find(|file| file.is_none()) {
                    *slot = Some(path.to_owned());
                    true
                } else {
                    false
                }
            };
            if first {
                // An attempt issues one range at a time and cannot issue
                // another until this reply. Two paused requests can belong
                // to distinct row groups of the same original file.
                pause.entered.wait().await;
                pause.resume.acquire().await.unwrap().forget();
            }
        }
        self.base
            .read_version_range(path, version, size, snapshot, offset, length)
            .await
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.base.metadata(path).await
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.base.symlink_metadata(path).await
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.base.canonicalize(path).await
    }
    fn open(&self, _path: &Path, _flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        unsupported()
    }
    async fn read(&self, _path: &Path) -> io::Result<Vec<u8>> {
        unsupported()
    }
    async fn read_dir(&self, _path: &Path) -> io::Result<Vec<DirEntry>> {
        unsupported()
    }
    async fn write(&self, _path: &Path, _data: &[u8]) -> io::Result<()> {
        unsupported()
    }
    async fn remove_file(&self, _path: &Path) -> io::Result<()> {
        unsupported()
    }
    async fn create_dir(&self, _path: &Path) -> io::Result<()> {
        unsupported()
    }
    async fn create_dir_all(&self, _path: &Path) -> io::Result<()> {
        unsupported()
    }
    async fn remove_dir(&self, _path: &Path) -> io::Result<()> {
        unsupported()
    }
    async fn remove_dir_all(&self, _path: &Path) -> io::Result<()> {
        unsupported()
    }
    async fn rename(&self, _from: &Path, _to: &Path) -> io::Result<()> {
        unsupported()
    }
    async fn set_readonly(&self, _path: &Path, _readonly: bool) -> io::Result<()> {
        unsupported()
    }
}

fn unsupported<T>() -> io::Result<T> {
    Err(io::ErrorKind::Unsupported.into())
}
