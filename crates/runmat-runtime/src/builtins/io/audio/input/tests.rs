use super::*;
use futures::executor::block_on;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn relative_audio_source_keeps_original_provider_and_cwd() {
    let _lock = fs::provider_override_lock();
    let selected = Arc::new(fs::MemoryFsProvider::with_current_dir("/selected"));
    let replacement = Arc::new(fs::MemoryFsProvider::with_current_dir("/replacement"));
    selected
        .write_project_path("/selected/tone.wav", b"selected")
        .expect("selected file");
    replacement
        .write_project_path("/replacement/tone.wav", b"replacement")
        .expect("replacement file");
    let _selected_guard = fs::replace_provider(selected);
    fs::set_current_dir("/selected").expect("selected cwd");
    let input = FsInputLease::capture(
        PathBuf::from("tone.wav"),
        &AUDIOREAD_ERROR_IO,
        AUDIOREAD_BUILTIN_NAME,
    )
    .expect("capture");
    assert_eq!(input.path, PathBuf::from("/selected/tone.wav"));
    let _replacement_guard = fs::replace_provider(replacement);
    fs::set_current_dir("/replacement").expect("replacement cwd");
    let mut opened = block_on(input.open()).expect("captured source open");
    assert_eq!(
            opened.opened_extent(),
            Some(8),
            "MemoryFS now supplies its own bounded opened snapshot, not a native memory-peak certificate"
        );
    let mut opened_bytes = [0; 8];
    opened
        .read_exact(&mut opened_bytes)
        .expect("opened snapshot");
    assert_eq!(&opened_bytes, b"selected");
    drop(opened);
    let bytes = block_on(input.provider.read(&input.path)).expect("captured read");
    assert_eq!(bytes, b"selected");
}
