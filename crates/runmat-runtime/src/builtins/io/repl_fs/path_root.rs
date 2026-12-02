use std::path::Path;

/// Whether `path` names its location without the current folder: an
/// absolute or rooted path, or a remote location (`s3://...`).
pub(crate) fn is_rooted_path(path: &Path) -> bool {
    path.is_absolute()
        || path.has_root()
        || runmat_filesystem::remote_location::is_remote_location(path)
}

#[cfg(test)]
mod tests {
    use super::is_rooted_path;
    use std::path::Path;

    #[test]
    fn distinguishes_rooted_and_relative_paths() {
        assert!(is_rooted_path(Path::new("/")));
        assert!(!is_rooted_path(Path::new("relative/path")));
        assert!(is_rooted_path(Path::new("s3://bucket/data")));
    }
}
