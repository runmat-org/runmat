use super::*;
use std::io::{Error, ErrorKind};

#[test]
fn only_not_found_establishes_an_unused_candidate() {
    for kind in [
        ErrorKind::PermissionDenied,
        ErrorKind::Unsupported,
        ErrorKind::Interrupted,
    ] {
        let mut calls = 0;
        let error = futures::executor::block_on(unused_path_with(Path::new("base"), |_| {
            calls += 1;
            std::future::ready(Err(Error::new(kind, "injected metadata failure")))
        }))
        .unwrap_err();
        assert_eq!(calls, 1);
        assert_eq!(error.identifier(), Some("RunMat:tempname:UnableToGenerate"));
    }
    let path = futures::executor::block_on(unused_path_with(Path::new("base"), |_| {
        std::future::ready(Err(Error::from(ErrorKind::NotFound)))
    }))
    .unwrap();
    assert_eq!(path.parent(), Some(Path::new("base")));
}

#[test]
fn existing_candidates_retry_with_distinct_names_and_a_bounded_budget() {
    let mut candidates = std::collections::HashSet::new();
    let error = futures::executor::block_on(unused_path_with(Path::new("base"), |path| {
        assert!(candidates.insert(path));
        std::future::ready(Ok(runmat_filesystem::FsMetadata::new(
            runmat_filesystem::FsFileType::File,
            0,
            None,
            false,
        )))
    }))
    .unwrap_err();
    assert_eq!(candidates.len(), MAX_ATTEMPTS);
    assert_eq!(error.identifier(), Some("RunMat:tempname:UnableToGenerate"));
}
