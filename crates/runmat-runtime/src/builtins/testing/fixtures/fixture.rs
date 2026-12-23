use std::sync::atomic::{AtomicU64, Ordering};

use runmat_value::{HandleRef, Value};

use super::path_fixture::PathConfiguration;
use crate::{build_runtime_error, BuiltinResult};

pub(super) const FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.Fixture");
pub(super) const PATH_FIXTURE_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.fixtures.PathFixture");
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
    name = "matlab.unittest.fixtures.TemporaryFolderFixture",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::fixtures::fixture"
)]
async fn temporary_folder_fixture(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::testing::ensure_testing_classes();
    if !args.is_empty() {
        return Err(testing_error(
            "TemporaryFolderFixture",
            "TemporaryFolderFixture: too many input arguments",
        ));
    }
    let create = crate::new_handle_object_builtin(TEMPORARY_FOLDER_FIXTURE_CLASS.into());
    let fixture = match &runtime {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    let fixture = crate::execution::RootedValue::in_optional_context(fixture, runtime.as_ref())?;
    set_handle_property(
        runtime.as_ref(),
        fixture.value(),
        "Name",
        Value::String("TemporaryFolderFixture".into()),
    )?;
    set_handle_property(
        runtime.as_ref(),
        fixture.value(),
        "Folder",
        Value::string(String::new()),
    )?;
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
        FixtureKind::TemporaryFolder => {
            let folder = temporary_folder_path();
            runmat_filesystem::create_dir_all_async(&folder)
                .await
                .map_err(|error| {
                    testing_error(
                        "applyFixture",
                        format!("applyFixture: could not create '{folder}': {error}"),
                    )
                })?;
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
                    &[Value::string(folder), Value::String("s".into())],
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
        }
    }
    Ok(fixture)
}

enum FixtureKind {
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
mod tests;
