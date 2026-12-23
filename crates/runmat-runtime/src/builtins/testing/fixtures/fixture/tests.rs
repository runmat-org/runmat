use super::*;
use std::sync::Arc;

fn with_path_fixture_fs() -> runmat_filesystem::ProviderGuard {
    let project = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir(
        "/fixture",
    ));
    project
        .write_project_path("/fixture/src/marker", b"")
        .unwrap();
    project
        .write_project_path("/fixture/src/nested/marker", b"")
        .unwrap();
    project
        .write_project_path("/fixture/src/private/marker", b"")
        .unwrap();
    runmat_filesystem::replace_provider(project)
}

async fn path_fixture(args: Vec<Value>) -> BuiltinResult<crate::execution::RootedValue> {
    super::path_fixture(
        None,
        crate::call::BuiltinArguments::from_borrowed(&args, None)?,
    )
    .await
}

async fn temporary_folder_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    super::temporary_folder_fixture(
        runtime,
        crate::execution::RootedValues::new(args)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    )
    .await
}
use futures::executor::block_on;

#[test]
fn constructors_create_concrete_handle_fixtures_without_applying_them() {
    let _serial = runmat_filesystem::provider_override_lock();
    let _provider = with_path_fixture_fs();
    let path_before = crate::builtins::common::path_state::current_path_string();
    let path = block_on(path_fixture(vec![
        Value::string("src"),
        Value::string("IncludingSubfolders"),
        Value::Bool(true),
        Value::string("Position"),
        Value::string("end"),
    ]))
    .unwrap();
    let Value::HandleObject(path_handle) = path.value() else {
        panic!("PathFixture must be a handle")
    };
    assert_eq!(path_handle.class_name, PATH_FIXTURE_CLASS.owned());
    let configuration = runmat_gc::gc_with_value(&path_handle.target, |value| match value {
        Value::Object(object) => PathConfiguration::from_object(object).unwrap(),
        _ => panic!("the PathFixture handle owns an object"),
    })
    .unwrap();
    assert_eq!(configuration.folders, ["/fixture/src"]);
    assert!(configuration.at_end && configuration.include_subfolders);
    assert_eq!(
        path_before,
        crate::builtins::common::path_state::current_path_string()
    );
    assert!(block_on(path_fixture(vec![Value::string("not-yet-created")])).is_err());
    let other = block_on(path_fixture(vec![
        Value::string("./src"),
        Value::string("Position"),
        Value::string("end"),
        Value::string("IncludingSubfolders"),
        Value::Num(1.0),
    ]))
    .unwrap();
    let live_path = Arc::new(crate::builtins::common::path_state::SearchPath::new(
        String::new(),
    ));
    let selected_runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_search_path(live_path.clone());
    let original =
        super::super::RetainedPathFixture::capture(&selected_runtime, path.value()).unwrap();
    let prebuilt =
        [super::super::RetainedPathFixture::capture(&selected_runtime, other.value()).unwrap()];
    let active = block_on(original.activate(&selected_runtime, &[])).unwrap();
    assert_eq!(active.receiver(), path.value());
    assert!(live_path.current_string().contains("nested"));
    assert!(!live_path.current_string().contains("private"));
    active.finish().unwrap();
    assert!(live_path.current_string().is_empty());
    let active = block_on(original.activate(&selected_runtime, &prebuilt)).unwrap();
    assert_eq!(active.receiver(), other.value());
    assert!(
        live_path.current_string().is_empty(),
        "a prebuilt fixture never performs setup"
    );
    active.finish().unwrap();

    let temporary = block_on(temporary_folder_fixture(None, vec![])).unwrap();
    let Value::HandleObject(temp_handle) = temporary.value() else {
        panic!("TemporaryFolderFixture must be a handle")
    };
    assert_eq!(
        temp_handle.class_name,
        TEMPORARY_FOLDER_FIXTURE_CLASS.owned()
    );
    runmat_gc::gc_with_value(&temp_handle.target, |value| {
        let Value::Object(object) = value else {
            panic!("fixture object")
        };
        assert_eq!(object.property("Folder"), Some(&Value::string("")));
    })
    .unwrap();
    assert_eq!(
        block_on(temporary_folder_fixture(None, vec![Value::Num(1.0)]))
            .unwrap_err()
            .identifier(),
        Some("RunMat:Testing:InvalidFixture")
    );
}

#[test]
fn application_outside_test_rejects_before_path_or_filesystem_work() {
    let _serial = runmat_filesystem::provider_override_lock();
    let _provider = with_path_fixture_fs();
    let receiver = crate::testing::test_case_object("", false);
    let path = block_on(path_fixture(vec![Value::string("src")])).unwrap();
    let error = block_on(apply_fixture(None, receiver.clone(), path.value().clone())).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidFixture"));
    assert!(error.to_string().contains("active test lifecycle"));

    let temporary = block_on(temporary_folder_fixture(None, vec![])).unwrap();
    let error = block_on(apply_fixture(None, receiver, temporary.value().clone())).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidFixture"));
    assert!(error.to_string().contains("active test lifecycle"));
}
