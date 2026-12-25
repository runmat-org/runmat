use runmat_builtins::{
    BuiltinDescriptor, DIAGNOSTICS_RECORDING_PLUGIN_DESCRIPTOR, TESTRUNNER_DESCRIPTOR,
    TEST_RUNNER_ERROR_TOO_MANY_OUTPUTS, TEST_RUNNER_RUN_DESCRIPTOR, TEST_RUNNER_RUN_OUTPUT_ERROR,
    WITH_DEFAULT_PLUGINS_DESCRIPTOR, WITH_NO_PLUGINS_DESCRIPTOR, WITH_TEXT_OUTPUT_DESCRIPTOR,
    XML_PLUGIN_FOR_JUNIT_DESCRIPTOR,
};
use runmat_value::Value;

use crate::testing::{
    DiagnosticRecordingSettings, RunnerTextOutput, TestRunnerExecution, TestRunnerOutput,
    TestVerbosity,
};
use crate::{build_runtime_error, BuiltinResult};

const TEST_RUNNER_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::UNIT_TEST_RUNNER;
const TEXT_OUTPUT_PROPERTY: &str = "__runmat_runner_text_output";
const RECORD_LOGGING_PROPERTY: &str = "__runmat_runner_record_logging";
const ARTIFACTS_ROOT_PROPERTY: &str = "ArtifactsRootFolder";
const PREBUILT_FIXTURES_PROPERTY: &str = "PrebuiltFixtures";
const JUNIT_FILENAME_PROPERTY: &str = "__runmat_junit_filename";
const JUNIT_DETAIL_PROPERTY: &str = "__runmat_junit_detail";
const XML_PLUGIN_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::UNIT_TEST_XML_PLUGIN;
const RECORDING_PLUGIN_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::UNIT_TEST_RECORDING_PLUGIN;

#[runmat_macros::runtime_builtin(
    name = "__runmat_test_plugin_store_in__",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
fn store_plugin_group_value(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = runtime
        .as_ref()
        .ok_or_else(|| runner_error("storeIn requires its selected group"))?;
    if args.len() != 3
        || crate::output_count::current_output_count_in(Some(runtime)).unwrap_or(0) != 0
    {
        return Err(runner_error(
            "storeIn needs the plugin, buffer and value, and returns no output",
        ));
    }
    crate::testing::store_group_value(runtime, &args[0], &args[1], &args[2])?;
    Ok(Value::output_list(Vec::new()))
}

#[runmat_macros::runtime_builtin(
    name = "__runmat_test_plugin_retrieve_from__",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
fn retrieve_plugin_group_value(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime
        .as_ref()
        .ok_or_else(|| runner_error("retrieveFrom requires its finalized group"))?;
    if crate::output_count::current_output_count_in(Some(runtime)).unwrap_or(1) > 1 {
        return Err(runner_error("retrieveFrom returns one value"));
    }
    let default = match args.len() {
        2 => None,
        4 if scalar_text(Some(runtime), &args[2])?
            .as_str()
            .eq_ignore_ascii_case("DefaultData") =>
        {
            Some(&args[3])
        }
        _ => {
            return Err(runner_error(
                "retrieveFrom needs the plugin and buffer, with optional DefaultData",
            ))
        }
    };
    let result = crate::testing::retrieve_group_value(runtime, &args[0], &args[1], default)?;
    crate::execution::RootedValue::in_context(result, runtime)
}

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
                ..TestRunnerOutput::default()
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
            ..TestRunnerOutput::default()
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
    name = "matlab.unittest.plugins.TAPPlugin.producingOriginalFormat",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn tap_plugin_12(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    validate_constructor_outputs(
        runtime.as_ref(),
        &runmat_builtins::TAP_PLUGIN_12_DESCRIPTOR,
        "matlab.unittest.plugins.TAPPlugin.producingOriginalFormat",
    )?;
    new_tap_plugin(runtime.as_ref(), args, false).await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.plugins.TAPPlugin.producingVersion13",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn tap_plugin_13(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    validate_constructor_outputs(
        runtime.as_ref(),
        &runmat_builtins::TAP_PLUGIN_13_DESCRIPTOR,
        "matlab.unittest.plugins.TAPPlugin.producingVersion13",
    )?;
    new_tap_plugin(runtime.as_ref(), args, true).await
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
    if !crate::is_handle_valid(handle) {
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

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.plugins.DiagnosticsRecordingPlugin",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn diagnostics_recording_plugin(
    runtime: Option<crate::context::RuntimeContext>,
    options: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    let runtime = runtime.as_ref();
    let identity = RECORDING_PLUGIN_CLASS.display_name();
    validate_constructor_outputs(runtime, &DIAGNOSTICS_RECORDING_PLUGIN_DESCRIPTOR, identity)?;
    let error = |message| {
        build_runtime_error(message)
            .with_identifier("RunMat:Testing:InvalidRecordingPlugin")
            .with_builtin(identity)
            .build()
    };
    if !DIAGNOSTICS_RECORDING_PLUGIN_DESCRIPTOR.accepts_input_count(options.len()) {
        return Err(error(
            "diagnostic recording options require name-value pairs",
        ));
    }
    let mut settings = DiagnosticRecordingSettings::default();
    let mut supplied = [false; 3];
    for pair in options.chunks_exact(2) {
        let (Some(name), Some(value)) = (pair.get(0), pair.get(1)) else {
            unreachable!("complete option pair");
        };
        let name = scalar_text(runtime, name)?;
        let slot = [
            "IncludingPassingDiagnostics",
            "OutputDetail",
            "LoggingLevel",
        ]
        .iter()
        .position(|key| key.eq_ignore_ascii_case(name.as_str()))
        .ok_or_else(|| error("unknown diagnostic recording option"))?;
        if std::mem::replace(&mut supplied[slot], true) {
            return Err(error(
                "diagnostic recording options may be supplied only once",
            ));
        }
        match slot {
            0 => {
                settings.include_passing = match value {
                    Value::Bool(flag) => *flag,
                    other => match TestVerbosity::from_numeric_scalar(other) {
                        Some(TestVerbosity::None) => false,
                        Some(TestVerbosity::Terse) => true,
                        _ => return Err(error(
                            "IncludingPassingDiagnostics requires scalar logical or numeric 0/1",
                        )),
                    },
                };
            }
            _ => {
                let level = TestVerbosity::from_option_value(runtime, value)?
                    .ok_or_else(|| error("verbosity requires a level from 0 to 4"))?;
                if slot == 1 {
                    settings.detail = level;
                } else {
                    settings.logging = level;
                }
            }
        }
    }
    crate::testing::ensure_testing_classes();
    crate::testing::ensure_verbosity_class();
    let create = crate::new_handle_object_builtin(RECORDING_PLUGIN_CLASS.into());
    let plugin = match runtime {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    let plugin = crate::execution::RootedValue::in_optional_context(plugin, runtime)?;
    let include = crate::execution::RootedValue::in_optional_context(
        Value::Bool(settings.include_passing),
        runtime,
    )?;
    set_runner_property(
        runtime,
        plugin.value(),
        "IncludePassingDiagnostics",
        &include,
    )?;
    let verbosity_class = runmat_types::standard::UNIT_TEST_VERBOSITY.owned();
    for (name, level) in [
        ("OutputDetail", settings.detail),
        ("LoggingLevel", settings.logging),
    ] {
        let level = crate::object::resolve::enumeration_value_in(
            runtime,
            &verbosity_class,
            level.member(),
        )?;
        set_runner_property(runtime, plugin.value(), name, &level)?;
    }
    Ok(plugin)
}

fn recording_plugin_settings(plugin: &Value) -> BuiltinResult<Option<DiagnosticRecordingSettings>> {
    let Value::HandleObject(handle) = plugin else {
        return Ok(None);
    };
    if !handle.class_name.is(RECORDING_PLUGIN_CLASS) {
        return Ok(None);
    }
    let invalid = || {
        build_runtime_error("invalid DiagnosticsRecordingPlugin")
            .with_identifier("RunMat:Testing:InvalidRecordingPlugin")
            .build()
    };
    if !crate::is_handle_valid(handle) {
        return Err(invalid());
    }
    runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            return Err(invalid());
        };
        if !object.is_class(RECORDING_PLUGIN_CLASS) || object.selected_class().is_some() {
            return Err(invalid());
        }
        let level = |name| match object.property(name) {
            Some(Value::Object(value)) => TestVerbosity::from_enum(value).ok_or_else(invalid),
            _ => Err(invalid()),
        };
        let Some(Value::Bool(include_passing)) = object.property("IncludePassingDiagnostics")
        else {
            return Err(invalid());
        };
        Ok(Some(DiagnosticRecordingSettings {
            include_passing: *include_passing,
            detail: level("OutputDetail")?,
            logging: level("LoggingLevel")?,
        }))
    })
    .map_err(|_| invalid())?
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
    let fixtures = crate::testing::empty_test_fixture_array(runtime)?;
    set_runner_property(
        runtime,
        runner.value(),
        PREBUILT_FIXTURES_PROPERTY,
        &fixtures,
    )?;
    // Preserve test execution in a host with no temporary-directory grant.
    // The host can still select an explicit writable root before running.
    let temporary_directory = {
        let _scope = runtime.map(crate::context::RuntimeContext::enter);
        crate::builtins::common::env::temp_dir().ok()
    };
    if let Some(path) = temporary_directory
        .as_deref()
        .and_then(std::path::Path::to_str)
    {
        let text = crate::call::argument_text::copy_str(path, runtime)?;
        let root = crate::execution::RootedValue::in_optional_context(
            Value::String(text.into()),
            runtime,
        )?;
        set_runner_property(runtime, runner.value(), ARTIFACTS_ROOT_PROPERTY, &root)?;
    }
    if let Some(recording) = output.recording {
        let level = crate::execution::RootedValue::in_optional_context(
            Value::Num(f64::from(recording.logging as u8)),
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
    name = "matlab.unittest.plugins.StopOnFailuresPlugin",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn stop_plugin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    validate_constructor_outputs(
        runtime.as_ref(),
        &runmat_builtins::STOP_PLUGIN_DESCRIPTOR,
        "matlab.unittest.plugins.StopOnFailuresPlugin",
    )?;
    if !args.is_empty() {
        return Err(runner_error("StopOnFailuresPlugin accepts no arguments"));
    }
    crate::testing::ensure_testing_classes();
    let create =
        crate::new_handle_object_builtin(runmat_types::standard::UNIT_TEST_STOP_PLUGIN.into());
    let plugin = match runtime.as_ref() {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    crate::execution::RootedValue::in_optional_context(plugin, runtime.as_ref())
}

const TAP_CLASS: runmat_types::StaticClassIdentity = runmat_types::standard::UNIT_TEST_TAP_PLUGIN;
const TAP_VERSION_PROPERTY: &str = "__runmat_tap_version13";

async fn new_tap_plugin(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    version13: bool,
) -> BuiltinResult<crate::execution::RootedValue> {
    if !args.is_empty() {
        return Err(runner_error("Console TAP output accepts no arguments"));
    }
    crate::testing::ensure_testing_classes();
    let create = crate::new_handle_object_builtin(TAP_CLASS.into());
    let plugin = match runtime {
        Some(runtime) => runtime.scope(create).await?,
        None => create.await?,
    };
    let plugin = crate::execution::RootedValue::in_optional_context(plugin, runtime)?;
    let setting =
        crate::execution::RootedValue::in_optional_context(Value::Bool(version13), runtime)?;
    set_runner_property(runtime, plugin.value(), TAP_VERSION_PROPERTY, &setting)?;
    Ok(plugin)
}

#[derive(Clone, Copy)]
pub enum TapFormat {
    Original,
    Version13,
}

pub fn tap_format(plugin: &Value) -> BuiltinResult<Option<TapFormat>> {
    let Value::HandleObject(handle) = plugin else {
        return Ok(None);
    };
    if !handle.class_name.is(TAP_CLASS) {
        return Ok(None);
    }
    let invalid = || runner_error("Invalid TAPPlugin instance");
    if !crate::is_handle_valid(handle) {
        return Err(invalid());
    }
    runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            return Err(invalid());
        };
        if !object.is_class(TAP_CLASS) || object.selected_class().is_some() {
            return Err(invalid());
        }
        match object.property(TAP_VERSION_PROPERTY) {
            Some(Value::Bool(true)) => Ok(Some(TapFormat::Version13)),
            Some(Value::Bool(false)) => Ok(Some(TapFormat::Original)),
            _ => Err(invalid()),
        }
    })
    .map_err(|_| invalid())?
}

enum RunnerPluginRole {
    Stop,
    Tap,
    Junit,
    Recording(DiagnosticRecordingSettings),
    Coverage,
}

/// Recognize a configured lifecycle route, not just a similarly named
/// object or an authored subclass whose hooks Core cannot execute.
fn select_runner_plugin(value: &Value) -> BuiltinResult<RunnerPluginRole> {
    if let Value::HandleObject(handle) = value {
        let class = runmat_types::standard::UNIT_TEST_STOP_PLUGIN;
        if handle.class_name.is(class) && crate::is_handle_valid(handle)
            && runmat_gc::gc_with_value(&handle.target, |target| matches!(target, Value::Object(object) if object.is_class(class) && object.selected_class().is_none())).unwrap_or(false){
            return Ok(RunnerPluginRole::Stop);
        }
    }
    if tap_format(value)?.is_some() {
        return Ok(RunnerPluginRole::Tap);
    }
    if junit_plugin_settings(value)?.is_some() {
        return Ok(RunnerPluginRole::Junit);
    }
    if let Some(settings) = recording_plugin_settings(value)? {
        return Ok(RunnerPluginRole::Recording(settings));
    }
    if let Value::Object(object) = value {
        if object.is_class(runmat_types::standard::UNIT_TEST_CODE_COVERAGE_PLUGIN)
            && object.selected_class().is_none()
            && matches!(
                object.property("Folders").or_else(|| object.property("Files")),
                Some(Value::StringArray(folders))
                    if !folders.data().is_empty()
                        && folders.data().iter().all(|name| name.as_str().is_some_and(|name| !name.is_empty()))
            )
            && matches!(object.property("IncludingSubfolders"), Some(Value::Bool(_)))
        {
            return Ok(RunnerPluginRole::Coverage);
        }
    }
    Err(crate::runtime_descriptor_error(
        "matlab.unittest.TestRunner.addPlugin",
        &runmat_builtins::TEST_RUNNER_UNSUPPORTED_PLUGIN_ERROR,
    ))
}

#[derive(Default)]
struct RunnerPluginSelection {
    stop_on_failure: bool,
    explicit_recording: Option<DiagnosticRecordingSettings>,
    coverage: bool,
}

impl RunnerPluginSelection {
    fn add(&mut self, role: RunnerPluginRole) -> BuiltinResult<()> {
        match role {
            RunnerPluginRole::Stop => self.stop_on_failure = true,
            RunnerPluginRole::Junit | RunnerPluginRole::Tap => {} // each selected destination gets a report
            RunnerPluginRole::Recording(settings) => {
                if self.explicit_recording.is_some() {
                    return Err(runner_error(
                        "only one explicit diagnostics recording plugin may be selected",
                    ));
                }
                self.explicit_recording = Some(settings);
            }
            RunnerPluginRole::Coverage => {
                if self.coverage {
                    return Err(runner_error(
                        "only one folder coverage plugin may be selected",
                    ));
                }
                self.coverage = true;
            }
        }
        Ok(())
    }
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
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::ADD_PLUGIN_DESCRIPTOR,
        &runmat_builtins::TEST_RUNNER_PLUGIN_OUTPUT_ERROR,
        "matlab.unittest.TestRunner.addPlugin",
        runtime.as_ref(),
    )?;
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
    let runner = crate::execution::RootedValue::in_optional_context(runner, runtime)?;
    let plugin = crate::execution::RootedValue::in_optional_context(plugin, runtime)?;
    let Value::HandleObject(handle) = runner.value() else {
        return Err(runner_error("addPlugin requires a TestRunner handle"));
    };
    if !handle.class_name.is(TEST_RUNNER_CLASS) {
        return Err(runner_error("addPlugin requires a TestRunner handle"));
    }
    use crate::object::handle_mutation::{HandleMutationError, SelectedHandleMutation};
    let mutation_error = |error| match error {
        HandleMutationError::Runtime(error) => error,
        HandleMutationError::Changed => {
            runner_error("the TestRunner changed before plugin registration")
        }
        _ => runner_error("addPlugin requires a live TestRunner"),
    };
    let mutation = SelectedHandleMutation::capture(runtime, handle).map_err(mutation_error)?;
    if mutation.original().selected_class().is_some() {
        return Err(runner_error("addPlugin requires a builtin TestRunner"));
    }
    let previous = match mutation.original().property("Plugins") {
        Some(Value::Cell(plugins)) if plugins.shape() == [1, plugins.data().len()] => {
            plugins.data()
        }
        _ => return Err(runner_error("TestRunner plugin storage is invalid")),
    };
    let mut selected = RunnerPluginSelection::default();
    for prior in previous {
        selected.add(select_runner_plugin(prior)?)?;
    }
    selected.add(select_runner_plugin(plugin.value())?)?;
    let count = previous
        .len()
        .checked_add(1)
        .ok_or_else(|| runner_error("TestRunner plugin count overflow"))?;
    let plugins = crate::execution::structure::cell::from_borrowed_values(
        runtime,
        &[1, count],
        previous.iter().chain(std::iter::once(plugin.value())),
    )?;
    let mut replacement = mutation.original().clone();
    crate::execution::object::replacement::replace_property(
        runtime,
        &mut replacement,
        "Plugins",
        plugins.value().clone(),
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
    mutation
        .publish_object(replacement, |_| Ok(()))
        .map_err(mutation_error)?;
    Ok(Value::output_list(Vec::new()))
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
    crate::output_count::validate_bounded_outputs_in(
        &TEST_RUNNER_RUN_DESCRIPTOR,
        &TEST_RUNNER_RUN_OUTPUT_ERROR,
        "matlab.unittest.TestRunner.run",
        runtime.as_ref(),
    )?;
    run_selected_suite(runtime, runner, suite, TestRunnerExecution::Serial).await
}

/// Native host ingress for the real parallel request. The language aliases
/// stay unregistered until the corresponding host contract is qualified.
#[doc(hidden)]
#[cfg(not(target_arch = "wasm32"))]
pub async fn run_in_selected_native_pool(
    runtime: crate::context::RuntimeContext,
    runner: Value,
    suite: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    const NAME: &str = "matlab.unittest.TestRunner.runInParallel";
    if !runtime.execution().supports_test_parallel_waves() {
        return Err(
            build_runtime_error("this session does not own a native parallel test pool")
                .with_identifier("RunMat:Testing:ParallelSuite")
                .with_builtin(NAME)
                .build(),
        );
    }
    crate::output_count::validate_bounded_outputs_in(
        &TEST_RUNNER_RUN_DESCRIPTOR,
        &TEST_RUNNER_RUN_OUTPUT_ERROR,
        NAME,
        Some(&runtime),
    )?;
    if !crate::testing::admits_test_suite(&suite) {
        return Err(runner_error(
            "the selected suite must contain concrete TestSuite cases",
        ));
    }
    run_selected_suite(
        Some(runtime),
        runner,
        suite,
        TestRunnerExecution::SelectedLocalProcessPool,
    )
    .await
}

async fn run_selected_suite(
    runtime: Option<crate::context::RuntimeContext>,
    runner: Value,
    suite: Value,
    execution: TestRunnerExecution,
) -> BuiltinResult<crate::execution::RootedValue> {
    let Value::HandleObject(handle) = &runner else {
        return Err(runner_error("TestRunner.run requires a TestRunner handle"));
    };
    if !handle.class_name.is(TEST_RUNNER_CLASS) || !crate::is_handle_valid(handle) {
        return Err(runner_error(
            "TestRunner.run requires a live TestRunner handle",
        ));
    }
    let selected_runner = runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            return Err(runner_error("TestRunner handle target is invalid"));
        };
        if !object.is_class(TEST_RUNNER_CLASS) || object.selected_class().is_some() {
            return Err(runner_error("TestRunner handle target is invalid"));
        }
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
                execution,
                stop_on_failure: false,
                text: text_output,
                recording: record_logging.map(|logging| DiagnosticRecordingSettings {
                    logging,
                    ..DiagnosticRecordingSettings::default()
                }),
                artifacts_root: None,
                prebuilt_fixtures: None,
            },
            object.property(ARTIFACTS_ROOT_PROPERTY).cloned(),
            object.property(PREBUILT_FIXTURES_PROPERTY).cloned(),
        ))
    })
    .map_err(|error| runner_error(format!("failed to read test runner: {error}")))??;
    let (plugins, mut output, artifact_root, prebuilt_fixtures) = selected_runner;
    if let Some(value) = prebuilt_fixtures {
        let _scope = runtime.as_ref().map(crate::context::RuntimeContext::enter);
        if !crate::testing::prebuilt_fixture_members(&value)?.is_empty() {
            output.prebuilt_fixtures = Some(crate::execution::RootedValue::in_optional_context(
                value,
                runtime.as_ref(),
            )?);
        }
    }
    if let Some(root) = artifact_root {
        let root = scalar_text(runtime.as_ref(), &root)?;
        if root.as_str().contains('\0') {
            return Err(runner_error(
                "ArtifactsRootFolder cannot contain a null character",
            ));
        }
        if !root.as_str().is_empty() {
            output.artifacts_root = Some(root);
        }
    }
    let mut selected = RunnerPluginSelection::default();
    for plugin in plugins.iter() {
        selected.add(select_runner_plugin(plugin)?)?;
    }
    output.stop_on_failure = selected.stop_on_failure;
    if let Some(recording) = selected.explicit_recording {
        output.recording = Some(recording);
    }
    crate::testing::run_test_suite_in_context(runtime, suite, plugins, output)?.await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestSuite.run",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testrunner"
)]
async fn run_suite(
    runtime: Option<crate::context::RuntimeContext>,
    suite: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    const NAME: &str = "matlab.unittest.TestSuite.run";
    crate::output_count::validate_bounded_outputs_in(
        &runmat_builtins::TEST_SUITE_RUN_DESCRIPTOR,
        &runmat_builtins::TEST_SUITE_RUN_OUTPUT_ERROR,
        NAME,
        runtime.as_ref(),
    )?;
    if !crate::testing::admits_test_suite(&suite) {
        return Err(
            build_runtime_error("TestSuite.run requires a selected TestSuite")
                .with_identifier("RunMat:Testing:InvalidSuite")
                .with_builtin(NAME)
                .build(),
        );
    }
    let suite = crate::execution::RootedValue::in_optional_context(suite, runtime.as_ref())?;
    let runner = new_runner(
        runtime.as_ref(),
        TestRunnerOutput::with_default_plugins(RunnerTextOutput::default()),
    )
    .await?;
    run(runtime, runner.value().clone(), suite.value().clone()).await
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
        let too_many_results =
            block_on(super::run(None, Value::Num(0.0), Value::Num(0.0))).unwrap_err();
        drop(requested);
        assert_eq!(
            extra.identifier(),
            Some("RunMat:Testing:TooManyRunnerOutputs")
        );
        assert_eq!(
            too_many_results.identifier(),
            Some("RunMat:Testing:TooManyRunOutputs")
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
        let unsupported = Value::Object(runmat_value::ObjectInstance::new(
            runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.owned(),
        ));
        let denied = add_plugin(None, runner.value().clone(), unsupported).unwrap_err();
        assert_eq!(
            denied.identifier(),
            Some("RunMat:Testing:UnsupportedRunnerPlugin")
        );

        let plugin = block_on(super::xml_plugin_for_junit(
            None,
            crate::call::BuiltinArguments::from_borrowed(&[Value::string("results.xml")], None)
                .unwrap(),
        ))
        .unwrap();
        let result = add_plugin(None, runner.value().clone(), plugin.value().clone()).unwrap();
        assert!(matches!(result, Value::OutputList(values) if values.is_empty()));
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
        assert_eq!(plugins.data()[0], *plugin.value());
    }
}
