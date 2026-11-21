use runmat_builtins::{
    BuiltinDescriptor, TESTRUNNER_DESCRIPTOR, TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS,
    WITH_DEFAULT_PLUGINS_DESCRIPTOR, WITH_NO_PLUGINS_DESCRIPTOR, WITH_TEXT_OUTPUT_DESCRIPTOR,
    XML_PLUGIN_FOR_JUNIT_DESCRIPTOR,
};
use runmat_value::Value;

use crate::testing::{RunnerTextOutput, TestRunnerOutput, TestVerbosity};
use crate::{build_runtime_error, BuiltinResult};

const TEST_RUNNER_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::UNIT_TEST_RUNNER;
const TEXT_OUTPUT_PROPERTY: &str = "__runmat_runner_text_output";
const RECORD_LOGGING_PROPERTY: &str = "__runmat_runner_record_logging";
const JUNIT_FILENAME_PROPERTY: &str = "__runmat_junit_filename";
const JUNIT_DETAIL_PROPERTY: &str = "__runmat_junit_detail";
const XML_PLUGIN_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::UNIT_TEST_XML_PLUGIN;

#[runmat_macros::runtime_builtin(
    name = "testrunner",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn testrunner(
    runtime: Option<crate::context::RuntimeContext>,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    validate_constructor_outputs(runtime, &TESTRUNNER_DESCRIPTOR, "testrunner")?;
    let output = if options.len().is_multiple_of(2) {
        TestRunnerOutput::with_default_plugins(parse_text_options(runtime, &options)?)
    } else {
        let preset = scalar_text(runtime, options.first().expect("odd argument count"))?;
        let options = options
            .range(1..)
            .map_err(|err| runner_error(err.to_string()))?;
        let settings = parse_text_options(runtime, &options)?;
        match preset.as_str() {
            name if name.eq_ignore_ascii_case("minimal") => TestRunnerOutput::default(),
            name if name.eq_ignore_ascii_case("textoutput") => TestRunnerOutput {
                text: Some(settings),
                record_logging: None,
            },
            _ => return Err(runner_error("testrunner: expected minimal or textoutput")),
        }
    };
    new_runner(runtime, output).await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestRunner.withDefaultPlugins",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn with_default_plugins(
    runtime: Option<crate::context::RuntimeContext>,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    validate_constructor_outputs(
        runtime.as_ref(),
        &WITH_DEFAULT_PLUGINS_DESCRIPTOR,
        "matlab.unittest.TestRunner.withDefaultPlugins",
    )?;
    let settings = parse_text_options(runtime.as_ref(), &options)?;
    new_runner(
        runtime.as_ref(),
        TestRunnerOutput::with_default_plugins(settings),
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestRunner.withTextOutput",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn with_text_output(
    runtime: Option<crate::context::RuntimeContext>,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    validate_constructor_outputs(
        runtime.as_ref(),
        &WITH_TEXT_OUTPUT_DESCRIPTOR,
        "matlab.unittest.TestRunner.withTextOutput",
    )?;
    let text_output = parse_text_options(runtime.as_ref(), &options)?;
    new_runner(
        runtime.as_ref(),
        TestRunnerOutput {
            text: Some(text_output),
            record_logging: None,
        },
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestRunner.withNoPlugins",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn with_no_plugins(
    runtime: Option<crate::context::RuntimeContext>,
) -> BuiltinResult<crate::execution::RootedValue> {
    validate_constructor_outputs(
        runtime.as_ref(),
        &WITH_NO_PLUGINS_DESCRIPTOR,
        "matlab.unittest.TestRunner.withNoPlugins",
    )?;
    new_runner(runtime.as_ref(), TestRunnerOutput::default()).await
}

fn validate_constructor_outputs(
    runtime: Option<&crate::context::RuntimeContext>,
    descriptor: &'static BuiltinDescriptor,
    builtin: &str,
) -> BuiltinResult<()> {
    crate::output_count::validate_bounded_outputs_in(
        descriptor,
        &TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS,
        builtin,
        runtime,
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.plugins.XMLPlugin.producingJUnitFormat",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn xml_plugin_for_junit(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    validate_constructor_outputs(
        runtime,
        &XML_PLUGIN_FOR_JUNIT_DESCRIPTOR,
        "matlab.unittest.plugins.XMLPlugin.producingJUnitFormat",
    )?;
    let filename = match args.first() {
        Some(filename) => filename,
        None => return Err(junit_plugin_error("expected an XML filename")),
    };
    let detail = match args.len() {
        1 => TestVerbosity::Detailed,
        3 if scalar_text(runtime, &args[1])?
            .as_str()
            .eq_ignore_ascii_case("OutputDetail") =>
        {
            TestVerbosity::from_option_value(runtime, &args[2])?.ok_or_else(|| {
                junit_plugin_error("OutputDetail requires a verbosity level from 0 to 4")
            })?
        }
        _ => {
            return Err(junit_plugin_error(
                "expected an XML filename and optional OutputDetail",
            ))
        }
    };
    let filename = scalar_text(runtime, filename)?;
    if filename.as_str().contains('\0')
        || !std::path::Path::new(filename.as_str())
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("xml"))
    {
        return Err(junit_plugin_error("report filename must end in .xml"));
    }
    crate::testing::ensure_testing_classes();
    let create = crate::new_handle_object_builtin(XML_PLUGIN_CLASS.into());
    let plugin = match runtime {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    let plugin = crate::execution::RootedValue::in_optional_context(plugin, runtime)?;
    let path = crate::execution::RootedValue::in_optional_context(
        Value::String(filename.into()),
        runtime,
    )?;
    let detail = crate::execution::RootedValue::in_optional_context(
        Value::Num(f64::from(detail as u8)),
        runtime,
    )?;
    set_runner_property(runtime, plugin.value(), JUNIT_FILENAME_PROPERTY, &path)?;
    set_runner_property(runtime, plugin.value(), JUNIT_DETAIL_PROPERTY, &detail)?;
    Ok(plugin)
}

pub struct JunitPluginSettings {
    pub filename: runmat_value::Utf8Text,
    pub detail: TestVerbosity,
}

/// Decode only a built-in XMLPlugin. The caller still owns filesystem admission.
pub fn junit_plugin_settings(plugin: &Value) -> BuiltinResult<Option<JunitPluginSettings>> {
    let Value::HandleObject(handle) = plugin else {
        return Ok(None);
    };
    if !handle.class_name.is(XML_PLUGIN_CLASS) {
        return Ok(None);
    }
    if !handle.valid {
        return Err(junit_plugin_error("invalid XMLPlugin instance"));
    }
    runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            return Err(junit_plugin_error("invalid XMLPlugin instance"));
        };
        if !object.is_class(XML_PLUGIN_CLASS) || object.selected_class().is_some() {
            return Err(junit_plugin_error("invalid XMLPlugin instance"));
        }
        let filename = match object.property(JUNIT_FILENAME_PROPERTY) {
            Some(Value::String(runmat_value::StringElement::Text(filename))) => filename.clone(),
            _ => return Err(junit_plugin_error("missing XMLPlugin filename")),
        };
        let detail = object
            .property(JUNIT_DETAIL_PROPERTY)
            .and_then(TestVerbosity::from_numeric_scalar)
            .ok_or_else(|| junit_plugin_error("invalid XMLPlugin verbosity"))?;
        Ok(Some(JunitPluginSettings { filename, detail }))
    })
    .map_err(|_| junit_plugin_error("invalid XMLPlugin instance"))?
}

fn junit_plugin_error(message: &str) -> crate::RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidXmlPlugin")
        .with_builtin("matlab.unittest.plugins.XMLPlugin.producingJUnitFormat")
        .build()
}

async fn new_runner(
    runtime: Option<&crate::context::RuntimeContext>,
    output: TestRunnerOutput,
) -> BuiltinResult<crate::execution::RootedValue> {
    crate::testing::ensure_testing_classes();
    let create = crate::new_handle_object_builtin(TEST_RUNNER_CLASS.into());
    let runner = match runtime {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    let runner = crate::execution::RootedValue::in_optional_context(runner, runtime)?;
    let plugins = crate::execution::structure::cell::from_values(runtime, &[1, 0], &[])?;
    set_runner_property(runtime, runner.value(), "Plugins", &plugins)?;
    if let Some(record_logging) = output.record_logging {
        let level = crate::execution::RootedValue::in_optional_context(
            Value::Num(f64::from(record_logging as u8)),
            runtime,
        )?;
        set_runner_property(runtime, runner.value(), RECORD_LOGGING_PROPERTY, &level)?;
    }
    let Some(text_output) = output.text else {
        return Ok(runner);
    };
    let settings = [
        (
            "Progress",
            Value::Num(f64::from(text_output.progress as u8)),
        ),
        (
            "Diagnostics",
            Value::Num(f64::from(text_output.diagnostics as u8)),
        ),
        ("Logging", Value::Num(f64::from(text_output.logging as u8))),
    ];
    let settings = crate::execution::construct_struct_from_fields_in_optional_context(
        runtime,
        settings.iter().map(|(key, value)| (*key, value)),
    )?;
    set_runner_property(runtime, runner.value(), TEXT_OUTPUT_PROPERTY, &settings)?;
    Ok(runner)
}

fn parse_text_options(
    runtime: Option<&crate::context::RuntimeContext>,
    options: &crate::call::BuiltinArguments,
) -> BuiltinResult<RunnerTextOutput> {
    if !options.len().is_multiple_of(2) {
        return Err(runner_error("TestRunner options must be name-value pairs"));
    }
    let mut settings = RunnerTextOutput::default();
    let mut saw_detail = false;
    let mut saw_logging = false;
    for pair in options.chunks_exact(2) {
        let (Some(key), Some(value)) = (pair.get(0), pair.get(1)) else {
            unreachable!("complete runner option pair");
        };
        let name = scalar_text(runtime, key)?;
        let (seen, detail) = if name.as_str().eq_ignore_ascii_case("OutputDetail") {
            (&mut saw_detail, true)
        } else if name.as_str().eq_ignore_ascii_case("LoggingLevel") {
            (&mut saw_logging, false)
        } else {
            return Err(build_runtime_error("expected OutputDetail or LoggingLevel")
                .with_identifier("RunMat:Testing:UnsupportedRunnerOption")
                .with_builtin("matlab.unittest.TestRunner")
                .build());
        };
        if std::mem::replace(seen, true) {
            return Err(runner_error(
                "TestRunner options may be specified only once",
            ));
        }
        let level = TestVerbosity::from_option_value(runtime, value)?.ok_or_else(|| {
            runner_error(
                "verbosity must be an integer from 0 to 4, its name, or a Verbosity member",
            )
        })?;
        if detail {
            settings.set_output_detail(level);
        } else {
            settings.logging = level;
        }
    }
    Ok(settings)
}

fn scalar_text(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> BuiltinResult<runmat_value::Utf8Text> {
    if !matches!(
        value,
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
    ) {
        return Err(runner_error("TestRunner options require scalar text names"));
    }
    crate::call::argument_text::convert(value, runtime)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestRunner.addPlugin",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
fn add_plugin(
    runtime: Option<crate::context::RuntimeContext>,
    runner: Value,
    plugin: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    crate::testing::ensure_testing_classes();
    let plugin_class = match &plugin {
        Value::Object(object) => Some(object.class_name()),
        Value::HandleObject(handle) => Some(&*handle.class_name),
        _ => None,
    };
    if !plugin_class.is_some_and(|identity| {
        crate::class_registry::is_class_or_subclass(
            identity,
            &runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.owned(),
        )
    }) {
        return Err(runner_error("addPlugin requires a TestRunnerPlugin"));
    }
    let Value::HandleObject(handle) = &runner else {
        return Err(runner_error("addPlugin requires a TestRunner handle"));
    };
    if !crate::class_registry::is_class_or_subclass(&handle.class_name, &TEST_RUNNER_CLASS.owned())
    {
        return Err(runner_error("addPlugin requires a TestRunner handle"));
    }
    let existing = runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) => match object.property("Plugins") {
            Some(Value::Cell(plugins))
                if plugins.rows == 1
                    && plugins.cols == plugins.data().len()
                    && plugins.shape() == [1, plugins.data().len()] =>
            {
                Ok(Some(plugins.clone()))
            }
            None => Ok(None),
            _ => Err(runner_error("TestRunner plugin storage is invalid")),
        },
        _ => Err(runner_error("TestRunner plugin storage is invalid")),
    })
    .map_err(|error| runner_error(format!("addPlugin failed: {error}")))??;
    let runner = crate::execution::RootedValue::in_optional_context(runner, runtime)?;
    let plugin = crate::execution::RootedValue::in_optional_context(plugin, runtime)?;
    let previous = existing.as_ref().map_or(&[][..], |cell| cell.data());
    let count = previous
        .len()
        .checked_add(1)
        .ok_or_else(|| runner_error("TestRunner plugin count overflow"))?;
    let plugins = crate::execution::structure::cell::from_borrowed_values(
        runtime,
        &[1, count],
        previous.iter().chain(std::iter::once(plugin.value())),
    )?;
    set_runner_property(runtime, runner.value(), "Plugins", &plugins)?;
    Ok(runner)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestRunner.run",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn run(
    runtime: Option<crate::context::RuntimeContext>,
    runner: Value,
    suite: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    let Value::HandleObject(handle) = &runner else {
        return Err(runner_error("TestRunner.run requires a TestRunner handle"));
    };
    if !crate::class_registry::is_class_or_subclass(&handle.class_name, &TEST_RUNNER_CLASS.owned())
    {
        return Err(runner_error("TestRunner.run requires a TestRunner handle"));
    }
    let (plugins, output) = runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            return Err(runner_error("TestRunner handle target is invalid"));
        };
        let plugins = match object.property("Plugins") {
            Some(Value::Cell(plugins)) => plugins.data_owner().clone(),
            None => runmat_value::OutputListStorage::empty(),
            _ => return Err(runner_error("TestRunner plugin storage is invalid")),
        };
        let text_output = match object.property(TEXT_OUTPUT_PROPERTY) {
            None => None,
            Some(Value::Struct(settings)) => {
                let level = |name: &str| {
                    settings
                        .fields
                        .get(name)
                        .and_then(TestVerbosity::from_numeric_scalar)
                        .ok_or_else(|| runner_error("TestRunner text output settings are invalid"))
                };
                Some(RunnerTextOutput {
                    progress: level("Progress")?,
                    diagnostics: level("Diagnostics")?,
                    logging: level("Logging")?,
                })
            }
            _ => return Err(runner_error("TestRunner text output settings are invalid")),
        };
        let record_logging = object
            .property(RECORD_LOGGING_PROPERTY)
            .map(|level| {
                TestVerbosity::from_numeric_scalar(level)
                    .ok_or_else(|| runner_error("TestRunner diagnostic recording level is invalid"))
            })
            .transpose()?;
        Ok((
            plugins,
            TestRunnerOutput {
                text: text_output,
                record_logging,
            },
        ))
    })
    .map_err(|error| runner_error(format!("failed to read test runner: {error}")))??;
    crate::testing::run_test_suite_in_context(runtime, suite, plugins, output)?.await
}

fn set_runner_property(
    runtime: Option<&crate::context::RuntimeContext>,
    runner: &Value,
    name: &str,
    value: &crate::execution::RootedValue,
) -> BuiltinResult<()> {
    let Value::HandleObject(handle) = runner else {
        return Err(runner_error(
            "TestRunner construction did not return a handle",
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
                            "RunMat:Testing:InvalidRunner",
                            message,
                            source,
                        )
                    },
                    runner_error,
                )?;
                Ok(())
            }
            _ => Err(runner_error("TestRunner handle target is invalid")),
        }
    })
    .map_err(|error| runner_error(format!("TestRunner construction failed: {error}")))
    .and_then(std::convert::identity)
}

fn runner_error(message: impl Into<String>) -> crate::RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidRunner")
        .with_builtin("matlab.unittest.TestRunner")
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn with_text_output(
        runtime: Option<crate::context::RuntimeContext>,
        args: Vec<Value>,
    ) -> BuiltinResult<crate::execution::RootedValue> {
        super::with_text_output(
            runtime,
            crate::execution::RootedValues::new(args)
                .map_err(|error| error.into_runtime_error())?
                .into(),
        )
        .await
    }
    use futures::executor::block_on;

    #[test]
    fn text_runner_accepts_known_options_and_rejects_unknown_or_incomplete_pairs() {
        // Dynamic callers may bypass static inference. Reject two outputs
        // before processing constructor parameters or allocating a runner.
        let requested = crate::output_count::push_output_count(Some(2)).unwrap();
        let extra =
            block_on(with_text_output(None, vec![Value::string("OutputDetail")])).unwrap_err();
        drop(requested);
        assert_eq!(
            extra.identifier(),
            Some("RunMat:Testing:TooManyRunnerOutputs")
        );

        let odd = futures::executor::block_on(with_text_output(
            None,
            vec![Value::String("OutputDetail".into())],
        ))
        .unwrap_err();
        assert_eq!(odd.identifier(), Some("RunMat:Testing:InvalidRunner"));

        let invalid = futures::executor::block_on(with_text_output(
            None,
            vec![
                Value::String("UnknownOption".into()),
                Value::String("Verbose".into()),
            ],
        ))
        .unwrap_err();
        assert_eq!(
            invalid.identifier(),
            Some("RunMat:Testing:UnsupportedRunnerOption")
        );
        let options = crate::call::BuiltinArguments::from_borrowed(
            &[
                Value::string("OutputDetail"),
                Value::string("Terse"),
                Value::string("LoggingLevel"),
                Value::Int(runmat_value::IntValue::U64(4)),
            ],
            None,
        )
        .unwrap();
        assert_eq!(
            parse_text_options(None, &options).unwrap(),
            RunnerTextOutput {
                progress: TestVerbosity::Terse,
                diagnostics: TestVerbosity::Terse,
                logging: TestVerbosity::Verbose,
            }
        );
    }

    #[test]
    fn add_plugin_updates_the_public_cell_shape() {
        let runner = block_on(with_text_output(None, Vec::new())).unwrap();
        let plugin = Value::Object(runmat_value::ObjectInstance::new(
            runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.owned(),
        ));

        let updated = add_plugin(None, runner.value().clone(), plugin).unwrap();
        assert_eq!(updated.value(), runner.value());
        let plugins = block_on(crate::object::resolve::load_member(
            runner.value().clone(),
            "Plugins".into(),
            false,
            None,
        ))
        .unwrap();
        let Value::Cell(plugins) = plugins.value() else {
            panic!("runner.Plugins should be a cell array");
        };
        assert_eq!(plugins.shape, [1, 1]);
        assert_eq!(plugins.rows, 1);
        assert_eq!(plugins.cols, 1);
        assert_eq!(plugins.data().len(), 1);
    }
}
