#[cfg(not(target_arch = "wasm32"))]
use super::{
    class_folder_candidates_with_origin, directory_candidates_with_origin,
    find_all_files_with_extensions_with_origin, find_file_with_extensions_with_origin,
};
use super::{
    file_candidates, file_candidates_with_origin, FileCandidateOrigin, MEX_EXTENSIONS,
    PCODE_EXTENSIONS,
};
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn existing_candidates_keep_executable_first_match_and_shadowed_root_order() {
    let _provider_lock = runmat_filesystem::provider_override_lock();
    let temporary = tempfile::tempdir().expect("temporary roots");
    let first = temporary.path().join("first");
    let second = temporary.path().join("second");
    std::fs::create_dir_all(&first).expect("first root");
    std::fs::create_dir_all(&second).expect("second root");
    std::fs::write(first.join("__path_origin_fixture__.m"), b"% first").expect("first source");
    std::fs::write(second.join("__path_origin_fixture__.m"), b"% second").expect("second source");
    let path = format!(
        "{}{}{}",
        first.display(),
        crate::builtins::common::path_state::PATH_LIST_SEPARATOR,
        second.display()
    );
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_search_path(std::sync::Arc::new(
        crate::builtins::common::path_state::SearchPath::new(path),
    ));
    let _scope = crate::context::RuntimeContextGuard::enter(runtime);
    let all = futures::executor::block_on(find_all_files_with_extensions_with_origin(
        "__path_origin_fixture__",
        &[".m"],
        "test",
    ))
    .expect("ordered candidates");
    let selected = futures::executor::block_on(find_file_with_extensions_with_origin(
        "__path_origin_fixture__",
        &[".m"],
        "test",
    ))
    .expect("first candidate")
    .expect("source exists");
    assert_eq!(all.len(), 2);
    assert_eq!(all[0], selected);
    assert!(matches!(
        all[1].origin(),
        FileCandidateOrigin::SearchRoot { ordinal: 2, .. }
    ));
    let folders = directory_candidates_with_origin("__path_origin_fixture__", "test")
        .expect("directory facts");
    assert!(matches!(
        folders[1].origin(),
        FileCandidateOrigin::SearchRoot { ordinal: 1, relative, .. }
            if relative == &PathBuf::from("__path_origin_fixture__")
    ));
    let classes =
        class_folder_candidates_with_origin("Fixture", "test").expect("class-folder facts");
    assert!(matches!(
        classes[2].origin(),
        FileCandidateOrigin::SearchRoot { ordinal: 2, relative, .. }
            if relative == &PathBuf::from("@Fixture")
    ));
}

#[test]
fn explicit_files_only_match_requested_extensions() {
    let text = file_candidates("./data.txt", MEX_EXTENSIONS, "test").expect("candidates");
    assert!(text.is_empty());

    let pcode = file_candidates("./packed.p", PCODE_EXTENSIONS, "test").expect("candidates");
    assert_eq!(pcode, vec![PathBuf::from("./packed.p")]);
}

#[test]
fn extensionless_paths_respect_the_bare_file_option() {
    let source = file_candidates("./entry", &[".m"], "test").expect("candidates");
    assert_eq!(source, vec![PathBuf::from("./entry.m")]);

    let source_or_bare = file_candidates("./entry", &[".m", ""], "test").expect("candidates");
    assert_eq!(
        source_or_bare,
        vec![PathBuf::from("./entry"), PathBuf::from("./entry.m")]
    );
}

#[test]
fn package_candidate_keeps_selected_root_ordinal_and_relative_spelling() {
    let candidates = file_candidates_with_origin("pkg.leaf", &[".m"], "test")
        .expect("captured search-path candidates");
    let first = candidates.first().expect("current directory search root");
    assert!(matches!(
        &first.origin,
        FileCandidateOrigin::SearchRoot {
            ordinal: 0,
            relative,
            ..
        } if relative == &PathBuf::from("+pkg/leaf.m")
    ));
    assert!(first.path.ends_with("+pkg/leaf.m"));
}
