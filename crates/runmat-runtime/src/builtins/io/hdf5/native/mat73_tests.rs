use super::*;
use crate::context::{ComputationFiles, RuntimeContext, RuntimeContextGuard};

/// A cell names its elements by reference, also ones no group lists. A computation-only session
/// checks each where it is read.
#[test]
fn a_computation_only_session_checks_an_object_behind_a_reference() {
    let folder = tempfile::tempdir().unwrap();
    let file = File::create(folder.path().join("file.mat")).unwrap();
    let stored = file
        .new_dataset::<f64>()
        .shape(2)
        .external("other.bin", 0, 16);
    stored.create("stored").unwrap();
    let group = file.create_group("group").unwrap();
    group.link_external("other.h5", "/x", "x").unwrap();
    let read = |name: &str| {
        let reference = file.reference::<ObjectReference1>(name).unwrap();
        let mut reader = Reader {
            file: &file,
            depth: 0,
        };
        reader.dereference(&reference).err().unwrap_or_default()
    };
    let refused = "from other files or through links";
    for name in ["stored", "group"] {
        assert!(!read(name).contains(refused), "{name}");
    }
    let context = RuntimeContext::for_computation(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        Default::default(),
        ComputationFiles::none(),
    );
    let _session = RuntimeContextGuard::enter(context);
    for name in ["stored", "group"] {
        let error = read(name);
        assert!(error.contains(refused), "{name}: {error}");
    }
}
