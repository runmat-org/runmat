use super::is_rooted_path;
use std::path::Path;

#[test]
fn distinguishes_rooted_and_relative_paths() {
    assert!(is_rooted_path(Path::new("/")));
    assert!(!is_rooted_path(Path::new("relative/path")));
    assert!(is_rooted_path(Path::new("s3://bucket/data")));
}
