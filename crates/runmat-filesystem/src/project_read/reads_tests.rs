use super::*;
use crate::{MemoryFsProvider, NativeFsProvider};
use futures::executor::block_on;

fn project() -> (tempfile::TempDir, PathBuf) {
    let place = tempfile::tempdir().unwrap();
    let root = place.path().canonicalize().unwrap().join("project");
    std::fs::create_dir_all(root.join("data")).unwrap();
    std::fs::write(root.join("data/lift.csv"), "1,2").unwrap();
    (place, root)
}

fn noting(root: &Path) -> (ProjectReadProvider, ProjectReads) {
    let reads = ProjectReads::default();
    let files = block_on(ProjectReadProvider::open_project(
        Arc::new(NativeFsProvider),
        root,
    ))
    .unwrap();
    (files.noting_reads(reads.clone()), reads)
}

#[test]
fn a_read_file_a_missing_file_and_a_listed_folder_are_noted() {
    let (_place, root) = project();
    let (files, reads) = noting(&root);
    assert!(reads.paths().is_empty());
    block_on(files.read(&root.join("data/../data/lift.csv"))).unwrap();
    assert_eq!(reads.paths(), ["/data/lift.csv"]);
    block_on(files.read(&root.join("tables/more/drag.csv"))).unwrap_err();
    block_on(files.read_dir(&root.join("data"))).unwrap();
    assert_eq!(
        reads.paths(),
        ["/data", "/data/", "/data/lift.csv", "/tables/more/drag.csv"]
    );
}

#[test]
fn a_path_outside_the_project_is_not_noted() {
    let (_place, root) = project();
    let (files, reads) = noting(&root);
    block_on(files.read(&root.join("../private.csv"))).unwrap_err();
    assert!(reads.paths().is_empty());
}

#[cfg(unix)]
#[test]
fn a_link_and_the_file_it_names_are_noted() {
    let (_place, root) = project();
    std::os::unix::fs::symlink("data", root.join("latest")).unwrap();
    let (files, reads) = noting(&root);
    block_on(files.read(&root.join("latest/lift.csv"))).unwrap();
    assert_eq!(reads.paths(), ["/data/lift.csv", "/latest"]);
}

#[test]
fn a_provider_without_links_notes_the_same_paths() {
    let disk = MemoryFsProvider::new();
    block_on(disk.create_dir_all(Path::new("/data"))).unwrap();
    block_on(disk.write(Path::new("/data/lift.csv"), b"1,2")).unwrap();
    let reads = ProjectReads::default();
    let files = block_on(ProjectReadProvider::open_project(
        Arc::new(disk),
        Path::new("/"),
    ))
    .unwrap()
    .noting_reads(reads.clone());
    block_on(files.read(Path::new("/data/lift.csv"))).unwrap();
    block_on(files.read(Path::new("/data/drag.csv"))).unwrap_err();
    assert_eq!(reads.paths(), ["/data/drag.csv", "/data/lift.csv"]);
}
