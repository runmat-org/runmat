use super::*;
use runmat_filesystem::{FsProvider, MemoryFsProvider};
use std::sync::Arc;

/// The async capture reads the same closure the synchronous walk reads from a full view.
#[test]
fn the_async_capture_reads_the_same_closure_as_a_full_view() {
    let _guard = runmat_filesystem::provider_override_lock();
    let provider = Arc::new(MemoryFsProvider::with_current_dir("/p"));
    let files = [
        (
            "/p/sim/study.assembly",
            "import { arm } from \"../mech/arm\"\n\nassembly study {\n    instance arm : arm\n}\n",
        ),
        (
            "/p/mech/arm/arm.part",
            "part arm {\n    feature s = import(source = \"./arm.step\", digest = arm_step)\n}\n",
        ),
        ("/p/mech/arm/arm.step", "ISO-10303-21;"),
        ("/p/elsewhere/unrelated.part", "runmat 0.7\n"),
        ("/p/mech/arm/notes.md", "not a design file"),
    ];
    for (path, text) in files {
        let path = Path::new(path);
        futures::executor::block_on(provider.create_dir_all(path.parent().unwrap())).unwrap();
        futures::executor::block_on(provider.write(path, text.as_bytes())).unwrap();
    }
    let view = files
        .iter()
        .map(|(path, text)| (std::path::PathBuf::from(path), text.as_bytes().to_vec()))
        .collect::<BTreeMap<_, _>>();
    let root = "/p/sim/study.assembly";
    let expected = gather(
        root,
        files[0].1.to_owned(),
        &super::super::CapturedDesignFiles(&view),
    );
    let captured = runmat_filesystem::with_provider_override(provider, || {
        futures::executor::block_on(capture(root, files[0].1.to_owned()))
    });
    assert_eq!(captured, expected);
    assert!(captured.contains_key("/p/mech/arm/arm.step"));
    assert!(!captured.contains_key("/p/elsewhere/unrelated.part"));
}
