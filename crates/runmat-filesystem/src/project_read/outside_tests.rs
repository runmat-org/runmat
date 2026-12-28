//! A path outside the project is refused by its text: the disk is not asked about it.

use super::*;
use crate::{FsFileType, OpenFlags};
use futures::executor::block_on;
use std::sync::Mutex;

/// A disk with one project, `lift.csv` in it and two links, that keeps every path it is asked about.
struct Recording {
    root: PathBuf,
    elsewhere: PathBuf,
    asked: Mutex<Vec<PathBuf>>,
}

impl Recording {
    fn ask(&self, path: &Path) {
        self.asked.lock().unwrap().push(path.to_path_buf());
    }
    fn kind(&self, path: &Path) -> io::Result<FsFileType> {
        self.ask(path);
        let rest = path.strip_prefix(&self.root).ok();
        match rest.and_then(Path::to_str) {
            Some("") => Ok(FsFileType::Directory),
            Some("lift.csv") => Ok(FsFileType::File),
            Some("inside" | "away") => Ok(FsFileType::Symlink),
            _ => Err(io::ErrorKind::NotFound.into()),
        }
    }
}

#[async_trait(?Send)]
impl FsProvider for Recording {
    fn open(&self, path: &Path, _: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        self.ask(path);
        Err(io::ErrorKind::Unsupported.into())
    }
    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.kind(path).map(|_| b"1,2".to_vec())
    }
    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        Ok(FsMetadata::new(self.kind(path)?, 3, None, true))
    }
    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata(path).await
    }
    async fn read_link(&self, path: &Path) -> io::Result<PathBuf> {
        self.ask(path);
        Ok(if path.ends_with("inside") {
            "lift.csv".into()
        } else {
            self.elsewhere.clone()
        })
    }
    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        self.kind(path).map(|_| path.to_path_buf())
    }
    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        self.ask(path);
        Ok(Vec::new())
    }
    async fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
        unreachable!()
    }
    async fn remove_file(&self, _: &Path) -> io::Result<()> {
        unreachable!()
    }
    async fn create_dir(&self, _: &Path) -> io::Result<()> {
        unreachable!()
    }
    async fn create_dir_all(&self, _: &Path) -> io::Result<()> {
        unreachable!()
    }
    async fn remove_dir(&self, _: &Path) -> io::Result<()> {
        unreachable!()
    }
    async fn remove_dir_all(&self, _: &Path) -> io::Result<()> {
        unreachable!()
    }
    async fn rename(&self, _: &Path, _: &Path) -> io::Result<()> {
        unreachable!()
    }
    async fn set_readonly(&self, _: &Path, _: bool) -> io::Result<()> {
        unreachable!()
    }
}

#[test]
fn a_path_outside_the_project_is_refused_without_asking_the_disk() {
    let (root, elsewhere) = if cfg!(windows) {
        (r"C:\work\project", r"\\server\share\lift.csv")
    } else {
        ("/work/project", "/net/server/lift.csv")
    };
    let root = PathBuf::from(root);
    let elsewhere = PathBuf::from(elsewhere);
    let disk = Arc::new(Recording {
        root: root.clone(),
        elsewhere: elsewhere.clone(),
        asked: Mutex::default(),
    });
    let files = block_on(ProjectReadProvider::open_project(disk.clone(), &root)).unwrap();
    for path in ["lift.csv", "inside", "../project/lift.csv"] {
        assert_eq!(
            block_on(files.read(&root.join(path))).unwrap(),
            b"1,2",
            "{path}"
        );
    }
    disk.asked.lock().unwrap().clear();

    for path in [
        elsewhere.clone(),
        root.join("../other/lift.csv"),
        root.join("..").join("..").join("lift.csv"),
        root.with_file_name("project-other").join("lift.csv"),
        root.join("away"),
    ] {
        let refused = [
            block_on(files.read(&path)).unwrap_err(),
            block_on(files.metadata(&path)).unwrap_err(),
            block_on(files.canonicalize(&path)).unwrap_err(),
            block_on(files.read_dir(&path)).unwrap_err(),
            files.open(&path, &read_only_flags()).err().unwrap(),
        ];
        for error in refused {
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "{path:?}");
            assert!(
                error.to_string().contains("outside this project"),
                "{error}"
            );
        }
    }
    // The link itself is in the project. Where it points was only read.
    let asked = disk.asked.lock().unwrap();
    assert!(!asked.is_empty());
    assert!(
        asked.iter().all(|path| *path == root.join("away")),
        "{asked:?}"
    );
}

/// Looking beside the function for a missing file follows the same rule: the path is decided from
/// its text, and the disk is asked about files of the project only.
#[test]
fn a_missing_file_is_looked_for_only_in_the_project() {
    let (root, elsewhere) = if cfg!(windows) {
        (r"C:\work\project", r"\\server\share\lift.csv")
    } else {
        ("/work/project", "/net/server/lift.csv")
    };
    let root = PathBuf::from(root);
    let disk = Arc::new(Recording {
        root: root.clone(),
        elsewhere: elsewhere.into(),
        asked: Mutex::default(),
    });
    let files = block_on(ProjectReadProvider::open_project(disk.clone(), &root)).unwrap();
    let files = files.read_by_functions_in(root.join("parts"));
    disk.asked.lock().unwrap().clear();
    for path in [
        root.join("gone.csv"),
        root.join("parts/../../gone.csv"),
        root.join("../gone.csv"),
        root.join("../../gone.csv"),
        elsewhere.into(),
    ] {
        block_on(files.read(&path)).unwrap_err();
        files.open(&path, &read_only_flags()).err().unwrap();
    }
    let asked = disk.asked.lock().unwrap();
    assert!(asked.contains(&root.join("gone.csv")), "{asked:?}");
    assert!(asked.contains(&root.join("parts")), "{asked:?}");
    assert!(
        asked.iter().all(|path| path.starts_with(&root)),
        "{asked:?}"
    );
}

fn read_only_flags() -> OpenFlags {
    OpenFlags {
        read: true,
        ..OpenFlags::default()
    }
}

/// Windows writes a drive and a shared folder in two ways.
#[test]
fn both_ways_to_write_a_windows_folder_are_the_same_place() {
    use std::path::Prefix::*;
    let name = std::ffi::OsStr::new;
    let (server, other) = (name("server"), name("other"));
    let share = name("share");
    for (a, b, same) in [
        (Disk(b'C'), VerbatimDisk(b'C'), true),
        (VerbatimDisk(b'c'), Disk(b'C'), true),
        (Disk(b'C'), VerbatimDisk(b'D'), false),
        (UNC(server, share), VerbatimUNC(server, share), true),
        (UNC(name("SERVER"), share), VerbatimUNC(server, share), true),
        (UNC(other, share), VerbatimUNC(server, share), false),
        (UNC(server, other), VerbatimUNC(server, share), false),
        (Disk(b'C'), VerbatimUNC(server, share), false),
        (DeviceNS(name("C:")), Disk(b'C'), false),
    ] {
        assert_eq!(same_place(a, b), same, "{a:?} {b:?}");
        assert_eq!(same_place(b, a), same, "{b:?} {a:?}");
    }
}

#[cfg(windows)]
#[test]
fn a_path_is_below_a_folder_written_the_other_way() {
    for (path, folder, rest) in [
        (
            r"C:\work\data\lift.csv",
            r"\\?\C:\work",
            Some(r"data\lift.csv"),
        ),
        (r"\\?\C:\work\lift.csv", r"c:\work", Some("lift.csv")),
        (
            r"\\server\share\a.csv",
            r"\\?\UNC\server\share",
            Some("a.csv"),
        ),
        (
            r"\\?\UNC\server\share\a.csv",
            r"\\server\share",
            Some("a.csv"),
        ),
        (
            r"\\server\share\work\data\a.csv",
            r"\\?\UNC\server\share\work",
            Some(r"data\a.csv"),
        ),
        (r"\\server\share", r"\\?\UNC\server\share", Some("")),
        (r"\\?\UNC\server\share", r"\\server\share", Some("")),
        (r"C:\workshop\lift.csv", r"\\?\C:\work", None),
        (r"D:\work\lift.csv", r"\\?\C:\work", None),
        (r"\\other\share\a.csv", r"\\?\UNC\server\share", None),
    ] {
        let found = below(Path::new(path), Path::new(folder));
        assert_eq!(found, rest.map(PathBuf::from), "{path} in {folder}");
    }
}

/// The project was opened through another name, and a link in it names the real folder.
#[cfg(windows)]
#[test]
fn a_link_that_names_the_real_folder_stays_in_the_project() {
    let root = PathBuf::from(r"\\?\C:\work\project");
    let disk = Arc::new(Recording {
        root: root.clone(),
        elsewhere: r"C:\work\project\lift.csv".into(),
        asked: Mutex::default(),
    });
    let mut files = block_on(ProjectReadProvider::open_project(disk, &root)).unwrap();
    files.named = PathBuf::from(r"P:\");
    assert_eq!(block_on(files.read(Path::new(r"P:\away"))).unwrap(), b"1,2");
}
