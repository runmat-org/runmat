use super::super::{XmlCooperation, XmlOperation};
use super::*;

fn test_dir(name: &str) -> PathBuf {
    PathBuf::from(format!("/{name}"))
}

#[cfg(not(windows))]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rooted_xml_path_uses_selected_provider_without_cwd_prefix() {
    let _lock = fs::provider_override_lock();
    let selected = Arc::new(fs::MemoryFsProvider::with_current_dir(test_dir("selected")));
    let replacement = Arc::new(fs::MemoryFsProvider::with_current_dir(test_dir(
        "replacement",
    )));
    let absolute = test_dir("project").join("rooted.xml");
    selected
        .write_project_path(&absolute, b"<selected/>")
        .expect("selected source");
    replacement
        .write_project_path(&absolute, b"<replacement/>")
        .expect("replacement source");
    let _selected = fs::replace_provider(selected);
    fs::set_current_dir(test_dir("selected")).expect("selected cwd");
    let captured = XmlFsPath::capture(absolute.clone()).expect("absolute capture");
    assert_eq!(captured.path, absolute);
    let _replacement = fs::replace_provider(replacement);
    fs::set_current_dir(test_dir("replacement")).expect("replacement cwd");
    assert_eq!(
        futures::executor::block_on(captured.read_bytes()).unwrap(),
        b"<selected/>"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn captured_provider_and_relative_path_survive_ambient_swap() {
    let _lock = fs::provider_override_lock();
    let selected_dir = test_dir("selected");
    let replacement_dir = test_dir("replacement");
    let selected_path = selected_dir.join("test.xml");
    let replacement_path = replacement_dir.join("test.xml");
    let selected = Arc::new(fs::MemoryFsProvider::with_current_dir(selected_dir.clone()));
    let replacement = Arc::new(fs::MemoryFsProvider::with_current_dir(
        replacement_dir.clone(),
    ));
    selected
        .write_project_path(&selected_path, b"<selected/>")
        .expect("selected fixture");
    replacement
        .write_project_path(&replacement_path, b"<replacement/>")
        .expect("replacement fixture");
    let _selected = fs::replace_provider(selected.clone());
    fs::set_current_dir(&selected_dir).expect("selected cwd");
    let captured = XmlFsPath::capture(PathBuf::from("test.xml")).expect("capture");
    let _replacement = fs::replace_provider(replacement.clone());
    fs::set_current_dir(&replacement_dir).expect("replacement cwd");
    assert_eq!(
        futures::executor::block_on(captured.read_bytes()).unwrap(),
        b"<selected/>"
    );
    futures::executor::block_on(captured.write(b"<changed/>")).expect("selected write");
    assert_eq!(
        futures::executor::block_on(selected.read(&selected_path)).unwrap(),
        b"<changed/>"
    );
    assert_eq!(
        futures::executor::block_on(replacement.read(&replacement_path)).unwrap(),
        b"<replacement/>"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn encoded_xml_uses_the_captured_provider_after_ambient_swap() {
    let _lock = fs::provider_override_lock();
    let selected_dir = test_dir("selected");
    let replacement_dir = test_dir("replacement");
    let selected_path = selected_dir.join("encoded.xml");
    let replacement_path = replacement_dir.join("encoded.xml");
    let selected = Arc::new(fs::MemoryFsProvider::with_current_dir(selected_dir.clone()));
    let replacement = Arc::new(fs::MemoryFsProvider::with_current_dir(
        replacement_dir.clone(),
    ));
    selected
        .write_project_path(
            &selected_path,
            b"<?xml version='1.0' encoding='windows-1252'?><root>caf\xE9</root>",
        )
        .expect("encoded fixture");
    replacement
        .write_project_path(&replacement_path, b"<wrong/>")
        .expect("replacement fixture");
    let _selected = fs::replace_provider(selected);
    fs::set_current_dir(&selected_dir).expect("selected cwd");
    let captured = XmlFsPath::capture(PathBuf::from("encoded.xml")).expect("capture");
    let _replacement = fs::replace_provider(replacement);
    fs::set_current_dir(&replacement_dir).expect("replacement cwd");
    let bytes = futures::executor::block_on(captured.read_bytes()).expect("captured read");
    let mut cooperation = XmlCooperation::new(None, XmlOperation::XmlRead);
    let text = futures::executor::block_on(super::super::parser::decode_document_bytes(
        &bytes,
        &mut cooperation,
    ))
    .expect("declared source decoding");
    assert!(text.contains("café"));
    assert!(!text.contains("wrong"));
}
