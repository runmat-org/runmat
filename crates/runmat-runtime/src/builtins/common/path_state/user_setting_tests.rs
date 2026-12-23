use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn relative_setting_keeps_public_spelling_and_captured_namespace() {
    let _serial = fs::provider_override_lock();
    let (first, replacement) = ("/selected", "/replacement");
    let _first = fs::replace_provider(Arc::new(fs::MemoryFsProvider::with_current_dir(first)));
    let selected = CapturedUserPathAuthority::capture().expect("selected namespace");
    let _second = fs::replace_provider(Arc::new(fs::MemoryFsProvider::with_current_dir(
        replacement,
    )));
    let resolved = futures::executor::block_on(
        selected.resolve(&UserPathSetting::Custom("MiXeD/functions".into())),
    )
    .expect("captured namespace remains authoritative");
    assert_eq!(resolved.presentation, "MiXeD/functions");
    assert_eq!(
        resolved.search_segment.as_deref(),
        Path::new(first).join("MiXeD/functions").to_str()
    );
}

#[cfg(all(not(target_os = "macos"), not(windows), not(target_arch = "wasm32")))]
#[test]
fn linux_default_is_empty_until_documents_directory_exists() {
    let provider = Arc::new(fs::MemoryFsProvider::with_current_dir("/project"));
    let selected = CapturedUserPathAuthority {
        provider: provider.clone(),
        cwd: PathBuf::from("/project"),
        home: Some(PathBuf::from("/isolated-home")),
        installation: None,
        resource: None,
    };
    let missing = futures::executor::block_on(selected.resolve(&UserPathSetting::Default))
        .expect("missing Documents is an empty default on Linux");
    assert_eq!(missing.search_segment, None);
    futures::executor::block_on(provider.create_dir_all(Path::new("/isolated-home/Documents")))
        .expect("create only in isolated memory provider");
    let present = futures::executor::block_on(selected.resolve(&UserPathSetting::Default))
        .expect("existing Documents admits default");
    assert_eq!(
        present.search_segment.as_deref(),
        Some("/isolated-home/Documents/MATLAB")
    );
    assert!(
        futures::executor::block_on(
            provider.metadata(Path::new("/isolated-home/Documents/MATLAB"))
        )
        .is_err(),
        "Linux must not create the MATLAB child folder"
    );
}

#[cfg(any(target_os = "macos", windows, target_arch = "wasm32"))]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn supported_default_creation_uses_selected_provider_not_host_files() {
    let (cwd, home) = ("/project", "/isolated-home");
    let provider = Arc::new(fs::MemoryFsProvider::with_current_dir(cwd));
    let selected = CapturedUserPathAuthority {
        provider: provider.clone(),
        cwd: PathBuf::from(cwd),
        home: Some(PathBuf::from(home)),
        installation: None,
        resource: None,
    };
    let queried = futures::executor::block_on(selected.resolve(&UserPathSetting::Default))
        .expect("read-only default query");
    let expected = Path::new(home).join("Documents").join("MATLAB");
    assert_eq!(queried.search_segment.as_deref(), expected.to_str());
    assert!(futures::executor::block_on(provider.metadata(&expected)).is_err());
    let resolved = futures::executor::block_on(selected.resolve_after_reset())
        .expect("provider creates default folder");
    assert_eq!(resolved.search_segment.as_deref(), expected.to_str());
    assert!(futures::executor::block_on(provider.metadata(&expected))
        .expect("default folder metadata")
        .is_dir());
}
