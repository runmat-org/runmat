use std::sync::atomic::{AtomicU64, Ordering};

use runmat_value::{HandleRef, Value};

use super::path_fixture::PathConfiguration;
use crate::{build_runtime_error, BuiltinResult};

pub(super) const FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.Fixture");
pub(super) const PATH_FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.PathFixture");
const WORKING_FOLDER_FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.WorkingFolderFixture");

const SUPPRESSED_WARNINGS_FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.SuppressedWarningsFixture");

const CURRENT_FOLDER_FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.CurrentFolderFixture");

const TEMPORARY_FOLDER_FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.TemporaryFolderFixture");

static TEMPORARY_FOLDER_SEQUENCE: AtomicU64 = AtomicU64::new(1);

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.fixtures.PathFixture",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
async fn path_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::testing::ensure_testing_classes();
    let (configuration, legacy_path) = PathConfiguration::parse(runtime.as_ref(), &args).await?;
    let create = crate::new_handle_object_builtin(PATH_FIXTURE_CLASS.into());
    let fixture = match &runtime {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    let fixture = crate::execution::RootedValue::in_optional_context(fixture, runtime.as_ref())?;
    set_handle_property(
        runtime.as_ref(),
        fixture.value(),
        "Name",
        Value::String("PathFixture".into()),
    )?;
    let position = if configuration.at_end { "end" } else { "begin" };
    let folder_count = configuration.folders.len();
    let folders = runmat_value::StringArray::new(configuration.folders, vec![1, folder_count])
        .map_err(|error| testing_error("PathFixture", error))?;
    for (name, value) in [
        ("Path", Value::string(legacy_path)),
        ("Folders", Value::StringArray(folders)),
        (
            "IncludeSubfolders",
            Value::Bool(configuration.include_subfolders),
        ),
        (
            "Position",
            Value::CharArray(runmat_value::CharArray::new_row(position)),
        ),
    ] {
        set_handle_property(runtime.as_ref(), fixture.value(), name, value)?;
    }
    Ok(fixture)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.fixtures.WorkingFolderFixture",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
async fn working_folder_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    folder_fixture(runtime, args, WORKING_FOLDER_FIXTURE_CLASS).await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.fixtures.SuppressedWarningsFixture",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
async fn suppressed_warnings_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::testing::ensure_testing_classes();
    if args.len() != 1 {
        return Err(testing_error(
            "SuppressedWarningsFixture",
            "Expected one list of warning identifiers",
        ));
    }
    warning_ids(&args[0])?;
    named_fixture(
        runtime,
        SUPPRESSED_WARNINGS_FIXTURE_CLASS,
        "Warnings",
        args[0].clone(),
    )
    .await
}

fn warning_ids(value: &Value) -> BuiltinResult<Vec<String>> {
    use runmat_builtins::warning_semantics::WarningTarget;
    let bad = || {
        testing_error(
            "SuppressedWarningsFixture",
            "Expected nonempty warning identifiers",
        )
    };
    let ids = super::path_fixture::text_list(value, bad)?;
    for id in &ids {
        if !matches!(WarningTarget::parse(id),WarningTarget::Identifier(parsed) if parsed==id && !parsed.is_empty())
        {
            return Err(bad());
        }
    }
    Ok(ids)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.fixtures.CurrentFolderFixture",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
async fn current_folder_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    folder_fixture(runtime, args, CURRENT_FOLDER_FIXTURE_CLASS).await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.fixtures.TemporaryFolderFixture",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
async fn temporary_folder_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    folder_fixture(runtime, args, TEMPORARY_FOLDER_FIXTURE_CLASS).await
}

async fn folder_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    class: runmat_types::StaticClassIdentity,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::testing::ensure_testing_classes();
    let name = class.display_name().rsplit('.').next().unwrap();
    let folder = if class == CURRENT_FOLDER_FIXTURE_CLASS && args.len() == 1 {
        crate::builtins::common::validation::value_text_scalar_string(&args[0])
            .filter(|path| !path.is_empty())
            .ok_or_else(|| testing_error(name, "Expected a nonempty folder name"))?
    } else if class != CURRENT_FOLDER_FIXTURE_CLASS && args.is_empty() {
        String::new()
    } else {
        return Err(testing_error(
            name,
            format!("{name}: invalid number of arguments"),
        ));
    };
    named_fixture(runtime, class, "Folder", Value::string(folder)).await
}

async fn named_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    class: runmat_types::StaticClassIdentity,
    property: &str,
    value: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    let name = class.display_name().rsplit('.').next().unwrap();
    let create = crate::new_handle_object_builtin(class.into());
    let fixture = match &runtime {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    let fixture = crate::execution::RootedValue::in_optional_context(fixture, runtime.as_ref())?;
    set_handle_property(
        runtime.as_ref(),
        fixture.value(),
        "Name",
        Value::String(name.into()),
    )?;
    set_handle_property(runtime.as_ref(), fixture.value(), property, value)?;
    Ok(fixture)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.applyFixture",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
async fn apply_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    receiver: Value,
    fixture: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    validate_test_case(&receiver)?;
    let handle = fixture_handle(&fixture)?;
    let kind = fixture_kind(&handle)?;
    crate::testing::ensure_runtime_teardown_available_in(runtime.as_ref())
        .map_err(|message| testing_error("applyFixture", message))?;
    let fixture = crate::execution::RootedValue::in_optional_context(fixture, runtime.as_ref())?;
    match kind {
        FixtureKind::Path => {
            let runtime = runtime.as_ref().ok_or_else(|| {
                testing_error(
                    "applyFixture",
                    "PathFixture requires a selected test session",
                )
            })?;
            let path = runmat_gc::gc_with_value(&handle.target, |value| match value {
                Value::Object(object) if object.class_name() == handle.class_name.as_identity() => {
                    PathConfiguration::from_object(object)
                }
                _ => Err(testing_error("applyFixture", "invalid PathFixture handle")),
            })
            .map_err(|source| {
                testing_error("applyFixture", format!("fixture access failed: {source}"))
            })??;
            let scope = path.setup(runtime).await?;
            crate::testing::record_runtime_path_restore(runtime, scope)?;
        }
        FixtureKind::SuppressedWarnings => {
            let ids = runmat_gc::gc_with_value(&handle.target, |value| match value {
                Value::Object(object) => object.property("Warnings").map(warning_ids),
                _ => None,
            })
            .map_err(|e| testing_error("applyFixture", e.to_string()))?
            .ok_or_else(|| testing_error("applyFixture", "Invalid warning fixture"))??;
            for id in ids {
                let previous = crate::warnings::with_policy(|policy| policy.lookup_mode(&id));
                let args = crate::call::BuiltinArguments::from_borrowed(
                    &[Value::string(previous.keyword()), Value::string(id.clone())],
                    runtime.as_ref(),
                )?;
                crate::testing::record_runtime_teardown(
                    runtime.as_ref(),
                    Value::FunctionHandle("warning".into()),
                    args,
                )?;
                crate::warnings::with_policy(|policy| {
                    policy.set_identifier_mode(&id, crate::warnings::WarningMode::Off)
                });
            }
        }
        FixtureKind::CurrentFolder => {
            let folder = runmat_gc::gc_with_value(&handle.target, |value| match value {
                Value::Object(object) => object
                    .property("Folder")
                    .and_then(crate::builtins::common::validation::value_text_scalar_string),
                _ => None,
            })
            .map_err(|e| testing_error("applyFixture", e.to_string()))?
            .ok_or_else(|| testing_error("applyFixture", "Invalid current folder"))?;
            enter_folder(runtime.as_ref(), &folder).await?;
        }
        FixtureKind::TemporaryFolder | FixtureKind::WorkingFolder => {
            let path = runmat_filesystem::current_dir()
                .map_err(folder_error)?
                .join(temporary_folder_path());
            let folder = path
                .to_str()
                .ok_or_else(|| testing_error("applyFixture", "Non-Unicode temporary folder path"))?
                .to_owned();
            runmat_filesystem::create_dir_all_async(path.parent().expect("test folder parent"))
                .await
                .map_err(folder_error)?;
            // Never schedule recursive cleanup for an existing directory.
            runmat_filesystem::create_dir_async(&path)
                .await
                .map_err(folder_error)?;
            set_handle_property(
                runtime.as_ref(),
                fixture.value(),
                "Folder",
                Value::string(folder.clone()),
            )?;
            crate::testing::record_runtime_teardown(
                runtime.as_ref(),
                Value::FunctionHandle("rmdir".into()),
                crate::call::BuiltinArguments::from_borrowed(
                    &[Value::string(folder.clone()), Value::String("s".into())],
                    runtime.as_ref(),
                )?,
            )
            .map_err(|source| {
                build_runtime_error(source.message())
                    .with_builtin("applyFixture")
                    .with_identifier("RunMat:Testing:InvalidFixture")
                    .with_source(source)
                    .build()
            })?;
            if matches!(kind, FixtureKind::WorkingFolder) {
                // Teardowns run last-in first-out. Restore cwd before removal.
                enter_folder(runtime.as_ref(), &folder).await?;
            }
        }
    }
    Ok(fixture)
}

fn folder_error(error: std::io::Error) -> crate::RuntimeError {
    testing_error("applyFixture", error.to_string())
}

async fn enter_folder(
    runtime: Option<&crate::context::RuntimeContext>,
    folder: &str,
) -> BuiltinResult<()> {
    let previous = runmat_filesystem::current_dir().map_err(folder_error)?;
    let original = previous
        .to_str()
        .ok_or_else(|| testing_error("applyFixture", "Non-Unicode current folder path"))?;
    let args = crate::call::BuiltinArguments::from_borrowed(&[Value::string(original)], runtime)?;
    crate::testing::record_runtime_teardown(runtime, Value::FunctionHandle("cd".into()), args)?;
    runmat_filesystem::set_current_dir_async(folder)
        .await
        .map_err(folder_error)
}

#[derive(Clone, Copy)]
enum FixtureKind {
    SuppressedWarnings,
    CurrentFolder,
    WorkingFolder,
    Path,
    TemporaryFolder,
}

fn fixture_kind(handle: &HandleRef) -> BuiltinResult<FixtureKind> {
    if crate::class_registry::is_class_or_subclass(&handle.class_name, &PATH_FIXTURE_CLASS.owned())
    {
        return Ok(FixtureKind::Path);
    }
    if crate::class_registry::is_class_or_subclass(
        &handle.class_name,
        &TEMPORARY_FOLDER_FIXTURE_CLASS.owned(),
    ) {
        return Ok(FixtureKind::TemporaryFolder);
    }
    if handle
        .class_name
        .as_identity()
        .is(WORKING_FOLDER_FIXTURE_CLASS)
    {
        return Ok(FixtureKind::WorkingFolder);
    }
    if handle
        .class_name
        .as_identity()
        .is(CURRENT_FOLDER_FIXTURE_CLASS)
    {
        return Ok(FixtureKind::CurrentFolder);
    }
    if handle
        .class_name
        .as_identity()
        .is(SUPPRESSED_WARNINGS_FIXTURE_CLASS)
    {
        return Ok(FixtureKind::SuppressedWarnings);
    }
    let message = if crate::class_registry::is_class_or_subclass(
        &handle.class_name,
        &FIXTURE_CLASS.owned(),
    ) {
        format!(
            "applyFixture: fixture class '{}' does not have a setup implementation",
            handle.class_name
        )
    } else {
        format!(
            "applyFixture: '{}' is not a matlab.unittest.fixtures.Fixture",
            handle.class_name
        )
    };
    Err(testing_error("applyFixture", message))
}

fn temporary_folder_path() -> String {
    let sequence = TEMPORARY_FOLDER_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let identity = crate::testing::active_test_context()
        .map(|context| {
            format!(
                "{}-{}",
                &context.execution.test_id.as_str()[..12],
                context.execution.attempt
            )
        })
        .unwrap_or_else(|| "interactive-0".into());
    format!(".runmat/test-tmp/{identity}-{sequence}")
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestCase.getSharedTestFixtures",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
fn get_shared_test_fixtures(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    use crate::execution::object_array::{Class, ObjectArrayConstruction};

    let invalid = |message: &'static str| testing_error("getSharedTestFixtures", message);
    let runtime = runtime
        .as_ref()
        .ok_or_else(|| invalid("no selected test invocation"))?;
    let Some(receiver) = args.first() else {
        return Err(invalid("a TestCase receiver is required"));
    };
    let fixtures =
        crate::testing::selected_shared_fixture_receivers(runtime, receiver).map_err(invalid)?;
    let class_filter = match (args.len(), args.get(1)) {
        (1, _) => None,
        (2, Some(value @ (Value::String(_) | Value::StringArray(_) | Value::CharArray(_)))) => {
            Some(
                crate::call::argument_text::convert(value, Some(runtime))
                    .map_err(|_| invalid("fixture class must be a scalar class name"))?,
            )
        }
        (2, _) => return Err(invalid("fixture class must be a scalar class name")),
        _ => {
            return Err(invalid(
                "expected only the TestCase and an optional fixture class name",
            ))
        }
    };
    let matching = fixtures.iter().filter(|fixture| match fixture.value() {
        Value::HandleObject(handle) => class_filter
            .as_ref()
            .is_none_or(|filter| filter.as_str() == handle.class_name.as_identity().display_name()),
        _ => false,
    });
    let count = matching.clone().count();
    if count == 1 {
        return Ok(matching
            .clone()
            .next()
            .expect("one selected fixture")
            .clone());
    }
    let class = if count > 1
        || class_filter
            .as_ref()
            .is_some_and(|filter| filter.as_str() == PATH_FIXTURE_CLASS.display_name())
    {
        PATH_FIXTURE_CLASS
    } else {
        FIXTURE_CLASS
    };
    let mut output = ObjectArrayConstruction::new(
        Some(runtime),
        Class::Name(class.display_name()),
        count,
        &[1, count],
        std::iter::empty(),
        true,
    )?;
    for fixture in matching {
        output.push(fixture.value().clone())?;
    }
    output.finish()
}

fn fixture_handle(value: &Value) -> BuiltinResult<HandleRef> {
    match value {
        Value::HandleObject(handle) => Ok(handle.clone()),
        _ => Err(testing_error(
            "applyFixture",
            "applyFixture: fixture must be a handle fixture object",
        )),
    }
}

fn validate_test_case(receiver: &Value) -> BuiltinResult<()> {
    crate::testing::ensure_testing_classes();
    let class_name = match receiver {
        Value::Object(object) => Some(object.class_name()),
        Value::HandleObject(handle) => Some(&*handle.class_name),
        _ => None,
    };
    if class_name.is_some_and(|identity| {
        crate::class_registry::is_class_or_subclass(
            identity,
            &crate::testing::TEST_CASE_CLASS.owned(),
        )
    }) {
        Ok(())
    } else {
        Err(testing_error(
            "applyFixture",
            "applyFixture: first argument must be a TestCase",
        ))
    }
}

fn set_handle_property(
    runtime: Option<&crate::context::RuntimeContext>,
    handle: &Value,
    name: &str,
    value: Value,
) -> BuiltinResult<()> {
    let value = crate::execution::RootedValue::in_optional_context(value, runtime)?;
    let Value::HandleObject(handle) = handle else {
        return Err(testing_error(
            "applyFixture",
            "testing fixture construction did not produce a handle object",
        ));
    };
    runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<()> {
        match target {
            Value::Object(object) => {
                runmat_gc::gc_record_handle_write(&handle.target, value.value());
                crate::execution::object::replacement::replace_property(
                    runtime,
                    object,
                    name,
                    value.value().clone(),
                    |message, source| {
                        crate::context::host_allocation::host_allocation_runtime_error(
                            runtime,
                            "RunMat:Testing:InvalidFixture",
                            message,
                            source,
                        )
                    },
                    |message| testing_error("applyFixture", message),
                )?;
                Ok(())
            }
            _ => Err(testing_error(
                "applyFixture",
                "fixture handle does not reference an object",
            )),
        }
    })
    .map_err(|error| testing_error("applyFixture", format!("fixture mutation failed: {error}")))
    .and_then(std::convert::identity)
}

fn testing_error(builtin: &'static str, message: impl Into<String>) -> crate::RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidFixture")
        .with_builtin(builtin)
        .build()
}

#[cfg(test)]
mod tests {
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
            [
                super::super::RetainedPathFixture::capture(&selected_runtime, other.value())
                    .unwrap(),
            ];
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
        let error =
            block_on(apply_fixture(None, receiver.clone(), path.value().clone())).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidFixture"));
        assert!(error.to_string().contains("active test lifecycle"));

        let temporary = block_on(temporary_folder_fixture(None, vec![])).unwrap();
        let error = block_on(apply_fixture(None, receiver, temporary.value().clone())).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:Testing:InvalidFixture"));
        assert!(error.to_string().contains("active test lifecycle"));
    }
}
