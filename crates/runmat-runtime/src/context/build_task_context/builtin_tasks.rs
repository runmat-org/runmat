//! Built-in task classes in `matlab.buildtool.tasks`.
//!
//! The runtime registers these classes itself. A value of one of them holds
//! no callable: the runner recognizes the class of a task in an authored plan
//! and runs the matching built-in action. Registration fails when a source
//! class with the same name exists, so a user value cannot select a built-in
//! action, and an authored plan still cannot grant authority to any callable.

use super::{invalid, task_property, RuntimeContext};
use crate::BuiltinResult;
use runmat_types::StaticClassIdentity;
use runmat_value::{ObjectInstance, StringArray, Value};

/// The properties a built-in task class adds, with the rooted values that
/// keep its FileCollection properties alive until the task value holds them.
type TaskPropertyValues = (
    Vec<(&'static str, Value)>,
    Vec<crate::execution::RootedValue>,
);

pub(super) const CLEAN: StaticClassIdentity = runmat_types::standard::BUILD_CLEAN_TASK;
pub(super) const CODE_ISSUES: StaticClassIdentity = runmat_types::standard::BUILD_CODE_ISSUES_TASK;
pub(super) const TEST: StaticClassIdentity = runmat_types::standard::BUILD_TEST_TASK;
pub(super) const PCODE: StaticClassIdentity = runmat_types::standard::BUILD_PCODE_TASK;
pub(super) const MEX: StaticClassIdentity = runmat_types::standard::BUILD_MEX_TASK;

/// Every built-in task class, in registration order.
pub(super) const CLASSES: [StaticClassIdentity; 5] = [CLEAN, CODE_ISSUES, TEST, PCODE, MEX];

/// The action a built-in task class runs, with the settings read from the
/// task value when the plan was authored.
#[derive(Clone, Debug, PartialEq)]
pub enum BuiltInBuildTask {
    /// Delete the outputs and traces of the other tasks in the plan.
    Clean,
    /// Analyze source files and fail above the issue thresholds.
    CodeIssues(CodeIssuesTaskSettings),
    /// Run tests and fail when any test fails or is incomplete.
    Test(TestTaskSettings),
    /// Write one P-code file for each source file.
    Pcode(super::PcodeTaskSettings),
    /// Build one MEX file from the source files.
    Mex(super::MexTaskSettings),
}

#[derive(Clone, Debug, PartialEq)]
pub struct CodeIssuesTaskSettings {
    pub source_files: Vec<String>,
    pub include_subfolders: bool,
    pub error_threshold: f64,
    pub warning_threshold: f64,
    pub info_threshold: f64,
    /// Code Analyzer configuration: `active`, `factory` or a configuration
    /// file path.
    pub configuration: String,
    /// `Results` files: `.sarif` (SARIF report) or `.mat` (the report's
    /// properties, saved as the struct `issues`).
    pub results: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestTaskSettings {
    pub tests: Vec<String>,
    pub source_files: Vec<String>,
    pub include_subfolders: bool,
    /// Run only the tests with one of these tags (all tests when empty).
    pub tags: Vec<String>,
    /// `Selector`: run only the tests that satisfy it (and every `Tag`).
    pub selector: Option<crate::testing::selectors::TestSelector>,
    /// `OutputDetail` level 0-4 (`matlab.automation.Verbosity`); the
    /// runner default when absent.
    pub output_detail: Option<u8>,
    /// `LoggingLevel` level 0-4; the runner default when absent.
    pub logging_level: Option<u8>,
    /// `Strict`: a warning a test issues is a verification failure.
    pub strict: bool,
    /// `SupportingFiles`: test data and helper files. They are task inputs
    /// for incremental builds; coverage does not measure them.
    pub supporting_files: Vec<String>,
    /// `TestResults` files: `.html`, `.pdf`, `.xml` (JUnit) or `.mat`.
    pub test_results: Vec<String>,
    /// `CodeCoverageResults` files: `.html`, `.xml` (Cobertura) or `.mat`.
    pub code_coverage_results: Vec<String>,
}

/// Report file extensions each results property accepts.
pub(crate) const CODE_ISSUES_RESULT_FORMATS: &[&str] = &["sarif", "mat"];
pub(crate) const TEST_RESULT_FORMATS: &[&str] = &["html", "pdf", "xml", "mat"];
pub(crate) const COVERAGE_RESULT_FORMATS: &[&str] = &["html", "xml", "mat"];

/// Check that every results file has one of the accepted extensions.
pub(crate) fn validate_result_files(
    files: &[String],
    formats: &[&str],
    property: &str,
) -> BuiltinResult<()> {
    for file in files {
        let extension = std::path::Path::new(file)
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase);
        if !extension
            .as_deref()
            .is_some_and(|extension| formats.contains(&extension))
        {
            return Err(invalid(format!(
                "{property} file '{file}' must have one of the extensions {}",
                formats
                    .iter()
                    .map(|format| format!(".{format}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    }
    Ok(())
}

/// A TestTask `OutputDetail`/`LoggingLevel` value: an integer from 0 to 4,
/// a Verbosity member name, or a `matlab.automation.Verbosity` member.
/// A TestTask `Selector`: a `matlab.unittest.selectors` object, or `[]`
/// for none.
fn decode_selector(
    value: &Value,
) -> BuiltinResult<Option<crate::testing::selectors::TestSelector>> {
    match value {
        Value::Tensor(tensor) if tensor.is_empty() => Ok(None),
        other => crate::testing::selectors::TestSelector::from_value(other).map(Some),
    }
}

fn verbosity_level(value: &Value, name: &str) -> BuiltinResult<u8> {
    crate::testing::TestVerbosity::from_option_value(None, value)?
        .map(|level| level as u8)
        .ok_or_else(|| {
            invalid(format!(
                "{name} must be an integer from 0 to 4, a Verbosity name, or a matlab.automation.Verbosity member"
            ))
        })
}

/// The stored property value: empty for the runner default.
fn decode_verbosity_property(value: &Value, name: &str) -> BuiltinResult<Option<u8>> {
    match value {
        Value::Tensor(tensor) if tensor.is_empty() => Ok(None),
        _ => verbosity_level(value, name).map(Some),
    }
}

impl BuiltInBuildTask {
    pub(super) fn class(&self) -> StaticClassIdentity {
        match self {
            Self::Clean => CLEAN,
            Self::CodeIssues(_) => CODE_ISSUES,
            Self::Test(_) => TEST,
            Self::Pcode(_) => PCODE,
            Self::Mex(_) => MEX,
        }
    }

    /// The class name a task value of this kind displays.
    pub fn class_name(&self) -> &'static str {
        self.class().display_name()
    }

    /// The Description a constructed task has when none is given.
    pub fn default_description(&self) -> &'static str {
        match self {
            Self::Clean => "Delete task outputs and traces",
            Self::CodeIssues(_) => "Identify code issues",
            Self::Test(_) => "Run tests",
            Self::Pcode(_) => "Create P-code files",
            Self::Mex(_) => "Build MEX file",
        }
    }

    /// Inputs and DisableIncremental that a constructed task declares. A code
    /// issues task always runs. A test task runs incrementally only when it
    /// names source files, because the tests alone do not show what they test.
    pub fn declared_incremental(&self) -> super::BuildTaskIncremental {
        match self {
            Self::Clean => Default::default(),
            Self::CodeIssues(settings) => super::BuildTaskIncremental {
                inputs: settings.source_files.clone(),
                outputs: settings.results.clone(),
                disabled: true,
            },
            Self::Test(settings) => super::BuildTaskIncremental {
                inputs: settings
                    .tests
                    .iter()
                    .chain(&settings.source_files)
                    .chain(&settings.supporting_files)
                    .cloned()
                    .collect(),
                outputs: settings
                    .test_results
                    .iter()
                    .chain(&settings.code_coverage_results)
                    .cloned()
                    .collect(),
                disabled: settings.source_files.is_empty(),
            },
            Self::Pcode(settings) => super::BuildTaskIncremental {
                inputs: settings.source.clone(),
                outputs: settings.pcode_files.clone(),
                disabled: false,
            },
            Self::Mex(settings) => super::BuildTaskIncremental {
                inputs: settings.source_files.clone(),
                outputs: vec![settings.mex_file.clone()],
                disabled: false,
            },
        }
    }

    /// Values of the properties this class adds to `matlab.buildtool.Task`.
    /// The rooted values keep the FileCollection properties alive until the
    /// task value holds them.
    pub(super) fn property_values(
        &self,
        runtime: &RuntimeContext,
        root: &str,
    ) -> BuiltinResult<TaskPropertyValues> {
        if let Self::Pcode(settings) = self {
            let files = super::incremental::file_collection(runtime, root, &settings.pcode_files)?;
            return Ok((
                vec![
                    ("Source", string_column(&settings.source)?),
                    (
                        "OutputFolder",
                        Value::string(settings.output_folder.as_str()),
                    ),
                    ("Algorithm", Value::string(settings.algorithm.as_str())),
                    (
                        "PreserveSourceFolder",
                        Value::Bool(settings.preserve_source_folder),
                    ),
                    ("PcodeFiles", files.value().clone()),
                ],
                vec![files],
            ));
        }
        if let Self::Test(settings) = self {
            crate::testing::ensure_verbosity_class();
            let class = runmat_types::standard::UNIT_TEST_VERBOSITY.owned();
            let mut roots = Vec::new();
            let mut level = |level: Option<u8>| -> BuiltinResult<Value> {
                let Some(level) = level.and_then(crate::testing::TestVerbosity::from_level) else {
                    return Ok(Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])));
                };
                let member = crate::object::resolve::enumeration_value_in(
                    Some(runtime),
                    &class,
                    level.member(),
                )?;
                let value = member.value().clone();
                roots.push(member);
                Ok(value)
            };
            let output_detail = level(settings.output_detail)?;
            let logging_level = level(settings.logging_level)?;
            let selector = match &settings.selector {
                Some(selector) => {
                    let value = crate::testing::selectors::selector_value(runtime, selector)?;
                    let plain = value.value().clone();
                    roots.push(value);
                    plain
                }
                None => Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
            };
            let supporting =
                super::incremental::file_collection(runtime, root, &settings.supporting_files)?;
            let test_results =
                super::incremental::file_collection(runtime, root, &settings.test_results)?;
            let coverage = super::incremental::file_collection(
                runtime,
                root,
                &settings.code_coverage_results,
            )?;
            let collections = [
                supporting.value().clone(),
                test_results.value().clone(),
                coverage.value().clone(),
            ];
            roots.extend([supporting, test_results, coverage]);
            let [supporting, test_results, coverage] = collections;
            return Ok((
                vec![
                    ("Tests", string_column(&settings.tests)?),
                    ("SourceFiles", string_column(&settings.source_files)?),
                    (
                        "IncludeSubfolders",
                        Value::Bool(settings.include_subfolders),
                    ),
                    ("Tag", string_column(&settings.tags)?),
                    ("Selector", selector),
                    ("OutputDetail", output_detail),
                    ("LoggingLevel", logging_level),
                    ("Strict", Value::Bool(settings.strict)),
                    ("SupportingFiles", supporting),
                    ("TestResults", test_results),
                    ("CodeCoverageResults", coverage),
                ],
                roots,
            ));
        }
        if let Self::CodeIssues(settings) = self {
            let results = super::incremental::file_collection(runtime, root, &settings.results)?;
            return Ok((
                vec![
                    ("SourceFiles", string_column(&settings.source_files)?),
                    (
                        "IncludeSubfolders",
                        Value::Bool(settings.include_subfolders),
                    ),
                    ("ErrorThreshold", Value::Num(settings.error_threshold)),
                    ("WarningThreshold", Value::Num(settings.warning_threshold)),
                    ("InfoThreshold", Value::Num(settings.info_threshold)),
                    (
                        "Configuration",
                        Value::string(settings.configuration.as_str()),
                    ),
                    ("Results", results.value().clone()),
                ],
                vec![results],
            ));
        }
        if let Self::Mex(settings) = self {
            let files = super::incremental::file_collection(
                runtime,
                root,
                std::slice::from_ref(&settings.mex_file),
            )?;
            return Ok((
                vec![
                    ("SourceFiles", string_column(&settings.source_files)?),
                    (
                        "OutputFolder",
                        Value::string(settings.output_folder.as_str()),
                    ),
                    ("Filename", Value::string(settings.filename.as_str())),
                    ("Options", string_column(&settings.options)?),
                    ("MexFile", files.value().clone()),
                ],
                vec![files],
            ));
        }
        Ok((Vec::new(), Vec::new()))
    }
}

/// Names of the properties a built-in class adds to `matlab.buildtool.Task`.
pub(super) fn added_properties(class: StaticClassIdentity) -> &'static [&'static str] {
    if class == CODE_ISSUES {
        &[
            "SourceFiles",
            "IncludeSubfolders",
            "ErrorThreshold",
            "WarningThreshold",
            "InfoThreshold",
            "Configuration",
            "Results",
        ]
    } else if class == TEST {
        &[
            "Tests",
            "SourceFiles",
            "IncludeSubfolders",
            "Tag",
            "Selector",
            "OutputDetail",
            "LoggingLevel",
            "Strict",
            "SupportingFiles",
            "TestResults",
            "CodeCoverageResults",
        ]
    } else if class == PCODE {
        &[
            "Source",
            "OutputFolder",
            "Algorithm",
            "PreserveSourceFolder",
            "PcodeFiles",
        ]
    } else if class == MEX {
        &[
            "SourceFiles",
            "OutputFolder",
            "Filename",
            "Options",
            "MexFile",
        ]
    } else {
        &[]
    }
}

/// The built-in class of a task value, if it has one. Only the classes this
/// runtime registered count; a same-named source class is rejected.
pub(super) fn builtin_class(
    runtime: &RuntimeContext,
    task: &ObjectInstance,
) -> BuiltinResult<Option<StaticClassIdentity>> {
    let class = task.class_name();
    let Some(identity) = CLASSES.into_iter().find(|identity| class.is(*identity)) else {
        return Ok(None);
    };
    if crate::class_registry::issue_builtin_class_in_context(runtime, class).is_none() {
        return Err(invalid(format!(
            "{} is not the built-in task class",
            identity.display_name()
        )));
    }
    Ok(Some(identity))
}

/// Read the built-in action and its settings from a task value.
pub(super) fn decode(
    runtime: &RuntimeContext,
    task: &ObjectInstance,
) -> BuiltinResult<Option<BuiltInBuildTask>> {
    let Some(class) = builtin_class(runtime, task)? else {
        return Ok(None);
    };
    let patterns = |name: &str| super::decode_file_patterns(task_property(task, name)?, name);
    let include = || {
        logical(
            task_property(task, "IncludeSubfolders")?,
            "IncludeSubfolders",
        )
    };
    Ok(Some(if class == CLEAN {
        BuiltInBuildTask::Clean
    } else if class == CODE_ISSUES {
        BuiltInBuildTask::CodeIssues(CodeIssuesTaskSettings {
            source_files: patterns("SourceFiles")?,
            include_subfolders: include()?,
            error_threshold: threshold(task_property(task, "ErrorThreshold")?, "ErrorThreshold")?,
            warning_threshold: threshold(
                task_property(task, "WarningThreshold")?,
                "WarningThreshold",
            )?,
            info_threshold: threshold(task_property(task, "InfoThreshold")?, "InfoThreshold")?,
            configuration: code_analyzer_configuration(task_property(task, "Configuration")?)?,
            results: patterns("Results")?,
        })
    } else if class == PCODE {
        let text = |name: &str| {
            value_text(task_property(task, name)?)
                .ok_or_else(|| invalid(format!("{name} must be a string scalar")))
        };
        BuiltInBuildTask::Pcode(super::PcodeTaskSettings {
            source: patterns("Source")?,
            output_folder: text("OutputFolder")?,
            algorithm: text("Algorithm")?,
            preserve_source_folder: logical(
                task_property(task, "PreserveSourceFolder")?,
                "PreserveSourceFolder",
            )?,
            pcode_files: patterns("PcodeFiles")?,
        })
    } else if class == MEX {
        let text = |name: &str| {
            value_text(task_property(task, name)?)
                .ok_or_else(|| invalid(format!("{name} must be a string scalar")))
        };
        let mex_file = match patterns("MexFile")?.as_slice() {
            [one] => one.clone(),
            _ => return Err(invalid("MexFile must name one file")),
        };
        BuiltInBuildTask::Mex(super::MexTaskSettings {
            source_files: patterns("SourceFiles")?,
            output_folder: text("OutputFolder")?,
            filename: text("Filename")?,
            options: super::decode_task_names(task_property(task, "Options")?, "Options")?,
            mex_file,
        })
    } else {
        BuiltInBuildTask::Test(TestTaskSettings {
            tests: patterns("Tests")?,
            source_files: patterns("SourceFiles")?,
            include_subfolders: include()?,
            tags: super::decode_task_names(task_property(task, "Tag")?, "Tag")?,
            selector: decode_selector(task_property(task, "Selector")?)?,
            output_detail: decode_verbosity_property(
                task_property(task, "OutputDetail")?,
                "OutputDetail",
            )?,
            logging_level: decode_verbosity_property(
                task_property(task, "LoggingLevel")?,
                "LoggingLevel",
            )?,
            strict: logical(task_property(task, "Strict")?, "Strict")?,
            supporting_files: patterns("SupportingFiles")?,
            test_results: patterns("TestResults")?,
            code_coverage_results: patterns("CodeCoverageResults")?,
        })
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn task_pairs<'a>(
    class: &str,
    arguments: &'a [Value],
    prefix: usize,
) -> BuiltinResult<impl Iterator<Item = &'a [Value]>> {
    let name = format!("matlab.buildtool.tasks.{class}");
    let names = runmat_builtins::builtin_catalog_entry_by_name(&name)
        .and_then(|entry| entry.descriptor.option_names(prefix, arguments.len()))
        .ok_or_else(|| invalid(format!("{class} options must be name-value pairs")))?;
    Ok(names.map(move |i| &arguments[i..i + 2]))
}

/// Read constructor arguments for a built-in task class: the leading
/// positional text argument (source files or tests), then name-value pairs.
/// Returns the task, its Description and its Dependencies value.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn parse_constructor<'a>(
    class: &str,
    arguments: &'a [Value],
) -> BuiltinResult<(BuiltInBuildTask, Option<String>, Option<&'a Value>)> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let is_option_name = |value: &Value| {
        value_text_scalar_string(value).is_some_and(|name| {
            [
                "Description",
                "Dependencies",
                "SourceFiles",
                "IncludeSubfolders",
                "ErrorThreshold",
                "WarningThreshold",
                "InfoThreshold",
                "Configuration",
                "Algorithm",
                "PreserveSourceFolder",
                "Filename",
                "Options",
                "Tag",
                "OutputDetail",
                "LoggingLevel",
                "Results",
                "Strict",
                "Selector",
                "SupportingFiles",
                "TestResults",
                "CodeCoverageResults",
            ]
            .iter()
            .any(|option| option.eq_ignore_ascii_case(&name))
        })
    };
    if class == "PcodeTask" {
        return parse_pcode_constructor(arguments, is_option_name);
    }
    if class == "MexTask" {
        return parse_mex_constructor(arguments, is_option_name);
    }
    let positional = match arguments.first() {
        Some(first)
            if class != "CleanTask"
                && !(arguments.len().is_multiple_of(2) && is_option_name(first)) =>
        {
            Some(first)
        }
        _ => None,
    };
    let options = task_pairs(class, arguments, usize::from(positional.is_some()))?;
    let mut description = None;
    let mut dependencies = None;
    let mut source_files = None;
    let mut include_subfolders = None;
    let mut tags = None;
    let (mut output_detail, mut logging_level) = (None, None);
    let mut thresholds = [None, None, None];
    let mut configuration = None;
    let mut results = None;
    let mut strict = None;
    let mut selector = None;
    let mut supporting_files = None;
    let mut test_results = None;
    let mut coverage_results = None;
    for pair in options {
        let name = value_text_scalar_string(&pair[0])
            .ok_or_else(|| invalid(format!("{class} option names must be text")))?;
        let value = &pair[1];
        let lower = name.to_ascii_lowercase();
        match (class, lower.as_str()) {
            (_, "description") if description.is_none() => {
                description = Some(
                    value_text_scalar_string(value)
                        .ok_or_else(|| invalid("Description must be a string scalar"))?,
                );
            }
            (_, "dependencies") if dependencies.is_none() => dependencies = Some(value),
            ("CodeIssuesTask" | "TestTask", "sourcefiles") if source_files.is_none() => {
                source_files = Some(super::decode_file_patterns(value, "SourceFiles")?);
            }
            ("CodeIssuesTask" | "TestTask", "includesubfolders")
                if include_subfolders.is_none() =>
            {
                include_subfolders = Some(logical(value, "IncludeSubfolders")?);
            }
            ("TestTask", "tag") if tags.is_none() => {
                tags = Some(super::decode_task_names(value, "Tag")?);
            }
            ("TestTask", "outputdetail") if output_detail.is_none() => {
                output_detail = Some(verbosity_level(value, "OutputDetail")?);
            }
            ("TestTask", "logginglevel") if logging_level.is_none() => {
                logging_level = Some(verbosity_level(value, "LoggingLevel")?);
            }
            ("CodeIssuesTask", "errorthreshold") if thresholds[0].is_none() => {
                thresholds[0] = Some(threshold(value, "ErrorThreshold")?);
            }
            ("CodeIssuesTask", "warningthreshold") if thresholds[1].is_none() => {
                thresholds[1] = Some(threshold(value, "WarningThreshold")?);
            }
            ("CodeIssuesTask", "infothreshold") if thresholds[2].is_none() => {
                thresholds[2] = Some(threshold(value, "InfoThreshold")?);
            }
            ("CodeIssuesTask", "configuration") if configuration.is_none() => {
                configuration = Some(code_analyzer_configuration(value)?);
            }
            ("CodeIssuesTask", "results") if results.is_none() => {
                let files = super::decode_file_patterns(value, "Results")?;
                validate_result_files(&files, CODE_ISSUES_RESULT_FORMATS, "Results")?;
                results = Some(files);
            }
            ("TestTask", "selector") if selector.is_none() => {
                selector = decode_selector(value)?;
            }
            ("TestTask", "strict") if strict.is_none() => {
                strict = Some(logical(value, "Strict")?);
            }
            ("TestTask", "supportingfiles") if supporting_files.is_none() => {
                supporting_files = Some(super::decode_file_patterns(value, "SupportingFiles")?);
            }
            ("TestTask", "testresults") if test_results.is_none() => {
                let files = super::decode_file_patterns(value, "TestResults")?;
                validate_result_files(&files, TEST_RESULT_FORMATS, "TestResults")?;
                test_results = Some(files);
            }
            ("TestTask", "codecoverageresults") if coverage_results.is_none() => {
                let files = super::decode_file_patterns(value, "CodeCoverageResults")?;
                validate_result_files(&files, COVERAGE_RESULT_FORMATS, "CodeCoverageResults")?;
                coverage_results = Some(files);
            }
            _ => {
                return Err(invalid(format!(
                    "{class} does not accept the option '{name}' (or it was given twice)"
                )))
            }
        }
    }
    let positional = positional
        .map(|value| super::decode_file_patterns(value, "the first argument"))
        .transpose()?;
    let task = match class {
        "CleanTask" => BuiltInBuildTask::Clean,
        "CodeIssuesTask" => BuiltInBuildTask::CodeIssues(CodeIssuesTaskSettings {
            source_files: positional
                .or(source_files)
                .unwrap_or_else(|| vec![".".to_owned()]),
            include_subfolders: include_subfolders.unwrap_or(true),
            error_threshold: thresholds[0].unwrap_or(0.0),
            warning_threshold: thresholds[1].unwrap_or(f64::INFINITY),
            info_threshold: thresholds[2].unwrap_or(f64::INFINITY),
            configuration: configuration.unwrap_or_else(|| "active".to_owned()),
            results: results.unwrap_or_default(),
        }),
        _ => {
            let source_files = source_files.unwrap_or_default();
            let code_coverage_results = coverage_results.unwrap_or_default();
            if !code_coverage_results.is_empty() && source_files.is_empty() {
                return Err(invalid(
                    "CodeCoverageResults requires the SourceFiles of the code to measure",
                ));
            }
            BuiltInBuildTask::Test(TestTaskSettings {
                tests: positional.unwrap_or_else(|| vec![".".to_owned()]),
                source_files,
                include_subfolders: include_subfolders.unwrap_or(true),
                tags: tags.unwrap_or_default(),
                output_detail,
                logging_level,
                strict: strict.unwrap_or(false),
                selector,
                supporting_files: supporting_files.unwrap_or_default(),
                test_results: test_results.unwrap_or_default(),
                code_coverage_results,
            })
        }
    };
    Ok((task, description, dependencies))
}

/// `PcodeTask(source, outputFolder, Name=Value)`. `PcodeFiles` is filled in
/// by the caller, which can read the filesystem.
#[cfg(not(target_arch = "wasm32"))]
fn parse_pcode_constructor(
    arguments: &[Value],
    is_option_name: impl Fn(&Value) -> bool,
) -> BuiltinResult<(BuiltInBuildTask, Option<String>, Option<&Value>)> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let (Some(source), Some(output)) = (arguments.first(), arguments.get(1)) else {
        return Err(invalid(
            "PcodeTask requires the source code and the output folder",
        ));
    };
    if is_option_name(source) && arguments.len().is_multiple_of(2) {
        return Err(invalid(
            "PcodeTask requires the source code and the output folder",
        ));
    }
    let options = task_pairs("PcodeTask", arguments, 2)?;
    let mut settings = super::PcodeTaskSettings {
        source: super::decode_file_patterns(source, "source")?,
        output_folder: match super::decode_file_patterns(output, "outputFolder")?.as_slice() {
            [one] => one.clone(),
            _ => return Err(invalid("outputFolder must name one folder")),
        },
        algorithm: "R2022a".to_owned(),
        preserve_source_folder: false,
        pcode_files: Vec::new(),
    };
    let (mut description, mut dependencies) = (None, None);
    let mut seen = Vec::new();
    for pair in options {
        let given = value_text_scalar_string(&pair[0])
            .ok_or_else(|| invalid("PcodeTask option names must be text"))?;
        let name = given.to_ascii_lowercase();
        if seen.contains(&name) {
            return Err(invalid(format!(
                "PcodeTask option '{given}' was given twice"
            )));
        }
        let value = &pair[1];
        match name.as_str() {
            "description" => {
                description = Some(
                    value_text_scalar_string(value)
                        .ok_or_else(|| invalid("Description must be a string scalar"))?,
                )
            }
            "dependencies" => dependencies = Some(value),
            "algorithm" => {
                settings.algorithm = value_text_scalar_string(value)
                    .as_deref()
                    .and_then(super::pcode_task::parse_algorithm)
                    .ok_or_else(|| invalid("Algorithm must be \"R2022a\" or \"R2007b\""))?
                    .to_owned()
            }
            "preservesourcefolder" => {
                settings.preserve_source_folder = logical(value, "PreserveSourceFolder")?
            }
            _ => {
                return Err(invalid(format!(
                    "PcodeTask does not accept the option '{given}'"
                )))
            }
        }
        seen.push(name);
    }
    Ok((BuiltInBuildTask::Pcode(settings), description, dependencies))
}

/// `MexTask(sourceFiles, outputFolder, Name=Value)`. The caller fills in
/// `Filename` (when not given) and `MexFile`; the bool reports whether
/// `Filename` was given.
#[cfg(not(target_arch = "wasm32"))]
fn parse_mex_constructor(
    arguments: &[Value],
    is_option_name: impl Fn(&Value) -> bool,
) -> BuiltinResult<(BuiltInBuildTask, Option<String>, Option<&Value>)> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let missing = || invalid("MexTask requires the source files and the output folder");
    let (Some(source), Some(output)) = (arguments.first(), arguments.get(1)) else {
        return Err(missing());
    };
    if is_option_name(source) && arguments.len().is_multiple_of(2) {
        return Err(missing());
    }
    let options = task_pairs("MexTask", arguments, 2)?;
    let mut settings = super::MexTaskSettings {
        source_files: super::decode_file_patterns(source, "sourceFiles")?,
        output_folder: match super::decode_file_patterns(output, "outputFolder")?.as_slice() {
            [one] => one.clone(),
            _ => return Err(invalid("outputFolder must name one folder")),
        },
        filename: String::new(),
        options: Vec::new(),
        mex_file: String::new(),
    };
    if settings.source_files.is_empty() {
        return Err(missing());
    }
    let (mut description, mut dependencies) = (None, None);
    let mut seen = Vec::new();
    for pair in options {
        let given = value_text_scalar_string(&pair[0])
            .ok_or_else(|| invalid("MexTask option names must be text"))?;
        let name = given.to_ascii_lowercase();
        if seen.contains(&name) {
            return Err(invalid(format!("MexTask option '{given}' was given twice")));
        }
        let value = &pair[1];
        match name.as_str() {
            "description" => {
                description = Some(
                    value_text_scalar_string(value)
                        .ok_or_else(|| invalid("Description must be a string scalar"))?,
                )
            }
            "dependencies" => dependencies = Some(value),
            "filename" => {
                settings.filename = value_text_scalar_string(value)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| invalid("Filename must be a nonempty string scalar"))?
            }
            "options" => settings.options = super::decode_task_names(value, "Options")?,
            _ => {
                return Err(invalid(format!(
                    "MexTask does not accept the option '{given}'"
                )))
            }
        }
        seen.push(name);
    }
    Ok((BuiltInBuildTask::Mex(settings), description, dependencies))
}

/// Run the action of a code issues task: analyze the source files and fail
/// when the count of unsuppressed errors, warnings or information messages
/// exceeds its threshold.
pub async fn run_code_issues_task(
    runtime: &RuntimeContext,
    settings: &CodeIssuesTaskSettings,
) -> BuiltinResult<()> {
    use super::super::{AnalyzerConfiguration, AnalyzerSeverity};
    // The Results files are written before the thresholds are checked, so a
    // failing task still leaves its report.
    super::reports::write_code_issues_results(runtime, settings).await?;
    let reports = runtime
        .analyze_m_targets_with_configuration(
            "codeIssues",
            &settings.source_files,
            settings.include_subfolders,
            match settings.configuration.as_str() {
                "active" => AnalyzerConfiguration::Active,
                "factory" => AnalyzerConfiguration::Factory,
                file => AnalyzerConfiguration::File(std::path::PathBuf::from(file)),
            },
        )
        .await?;
    let mut counts = [0usize; 3];
    let mut listed = Vec::new();
    for report in &reports {
        for diagnostic in &report.diagnostics {
            if diagnostic.suppression.is_some() {
                continue;
            }
            let (slot, label) = match diagnostic.severity {
                AnalyzerSeverity::Error => (0, "error"),
                AnalyzerSeverity::Warning => (1, "warning"),
                AnalyzerSeverity::Information | AnalyzerSeverity::Help => (2, "info"),
            };
            counts[slot] += 1;
            let line = diagnostic
                .location
                .as_ref()
                .map(|location| format!(":{}", location.start_line))
                .unwrap_or_default();
            listed.push(format!(
                "{}{line}: {label}: {}",
                report.path.display(),
                diagnostic.message
            ));
        }
    }
    let limits = [
        ("errors", settings.error_threshold),
        ("warnings", settings.warning_threshold),
        ("information messages", settings.info_threshold),
    ];
    let exceeded = counts
        .iter()
        .zip(limits)
        .filter(|(count, (_, limit))| **count as f64 > *limit)
        .map(|(count, (label, limit))| format!("{count} {label} (threshold {limit})"))
        .collect::<Vec<_>>();
    if exceeded.is_empty() {
        return Ok(());
    }
    Err(crate::build_runtime_error(format!(
        "Code issues exceed the task thresholds: {}.\n{}",
        exceeded.join(", "),
        listed.join("\n")
    ))
    .with_identifier("RunMat:buildtool:CodeIssuesTaskFailed")
    .build())
}

/// Count the failed and incomplete results in a TestResult value returned by
/// `runtests`.
pub fn failed_test_results(results: &Value) -> BuiltinResult<(usize, usize)> {
    let flagged = |object: &ObjectInstance, name: &str| {
        matches!(object.property(name), Some(Value::Bool(true)))
    };
    let mut total = 0;
    let mut failed = 0;
    let mut count = |value: &Value| -> BuiltinResult<()> {
        let Value::Object(object) = value else {
            return Err(invalid(
                "runtests returned a value that is not a TestResult",
            ));
        };
        total += 1;
        if flagged(object, "Failed") || flagged(object, "Incomplete") {
            failed += 1;
        }
        Ok(())
    };
    match results {
        Value::ObjectArray(array) => array.data().iter().try_for_each(&mut count)?,
        value => count(value)?,
    }
    Ok((total, failed))
}

fn value_text(value: &Value) -> Option<String> {
    crate::builtins::common::validation::value_text_scalar_string(value)
}

fn string_column(values: &[String]) -> BuiltinResult<Value> {
    StringArray::new(values.to_vec(), vec![values.len(), 1])
        .map(Value::StringArray)
        .map_err(invalid)
}

fn scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(number) => Some(*number),
        Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        Value::Int(number) => number.try_to_u64().map(|number| number as f64),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .numeric_value_at(0)
            .map(|number| number.materialize_f64()),
        Value::LogicalArray(array) if array.data.len() == 1 => {
            Some(f64::from(u8::from(array.data[0] != 0)))
        }
        _ => None,
    }
}

pub(super) fn logical(value: &Value, name: &str) -> BuiltinResult<bool> {
    match scalar(value) {
        Some(0.0) => Ok(false),
        Some(1.0) => Ok(true),
        _ => Err(invalid(format!("{name} must be logical or numeric 0 or 1"))),
    }
}

fn threshold(value: &Value, name: &str) -> BuiltinResult<f64> {
    scalar(value)
        .filter(|number| *number >= 0.0 && (number.fract() == 0.0 || number.is_infinite()))
        .ok_or_else(|| invalid(format!("{name} must be a nonnegative integer or Inf")))
}

/// `CodeIssuesTask` `Configuration`: `"active"` (the default) or
/// `"factory"`, matched without regard to case, or the path of a Code
/// Analyzer configuration file.
fn code_analyzer_configuration(value: &Value) -> BuiltinResult<String> {
    let text = crate::builtins::common::validation::value_text_scalar_string(value)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| {
            invalid("Configuration must be \"active\", \"factory\" or a configuration file path")
        })?;
    Ok(match text.to_ascii_lowercase().as_str() {
        lower @ ("active" | "factory") => lower.to_owned(),
        _ => text,
    })
}
