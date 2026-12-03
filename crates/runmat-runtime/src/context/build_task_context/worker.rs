//! `buildtool -parallel` runs a task's actions on a parallel pool worker.
//!
//! TaskContext, Plan and Task values belong to the client session and have
//! no portable codec. The client therefore sends a plain struct: the plan's
//! property values, the selected task's position, and each action as a
//! function reference into the selected BuildFile. The worker compiles the
//! same BuildFile, so those references resolve to its own local functions.
//! `__runmat_buildtool_worker_action(descriptor, action, args...)` then
//! rebuilds the Plan and the TaskContext on the worker and calls the action
//! with that context and the task arguments.
//!
//! The worker's Plan has no `Project` value: a MATLAB project inspection is
//! held by the client session, and reading `context.Plan.Project` on a worker
//! raises `RunMat:buildplan:ProjectUnavailable`.

use super::builtin_tasks::{logical, CodeIssuesTaskSettings, TestTaskSettings};
use super::*;
use crate::builtins::common::mapped_callable::{CallableCallError, MappedCallable};
use runmat_value::{CellArray, StructValue};

fn text(value: &str) -> Value {
    Value::string(value)
}

fn strings(values: &[String]) -> BuiltinResult<Value> {
    string_row(&values.iter().map(String::as_str).collect::<Vec<_>>())
}

fn cell_row(values: Vec<Value>) -> BuiltinResult<Value> {
    let count = values.len();
    CellArray::new(values, 1, count)
        .map(Value::Cell)
        .map_err(invalid)
}

fn record(fields: Vec<(&str, Value)>) -> Value {
    Value::Struct(StructValue::from_fields_unbounded(
        fields
            .into_iter()
            .map(|(name, value)| (name.to_owned(), value)),
    ))
}

fn builtin_descriptor(builtin: Option<&BuiltInBuildTask>) -> BuiltinResult<Value> {
    let class = builtin.map_or("", BuiltInBuildTask::class_name);
    let mut fields = vec![("Class", text(class))];
    match builtin {
        None | Some(BuiltInBuildTask::Clean) => {}
        Some(BuiltInBuildTask::CodeIssues(settings)) => fields.extend([
            ("SourceFiles", strings(&settings.source_files)?),
            (
                "IncludeSubfolders",
                Value::Bool(settings.include_subfolders),
            ),
            ("ErrorThreshold", Value::Num(settings.error_threshold)),
            ("WarningThreshold", Value::Num(settings.warning_threshold)),
            ("InfoThreshold", Value::Num(settings.info_threshold)),
            ("Configuration", text(&settings.configuration)),
            ("Results", strings(&settings.results)?),
        ]),
        Some(BuiltInBuildTask::Test(settings)) => fields.extend([
            ("Tests", strings(&settings.tests)?),
            ("SourceFiles", strings(&settings.source_files)?),
            (
                "IncludeSubfolders",
                Value::Bool(settings.include_subfolders),
            ),
            ("Tag", strings(&settings.tags)?),
            (
                "Selector",
                text(
                    &settings
                        .selector
                        .as_ref()
                        .map(|selector| serde_json::to_string(selector).unwrap_or_default())
                        .unwrap_or_default(),
                ),
            ),
            (
                "OutputDetail",
                Value::Num(settings.output_detail.map_or(-1.0, f64::from)),
            ),
            (
                "LoggingLevel",
                Value::Num(settings.logging_level.map_or(-1.0, f64::from)),
            ),
            ("Strict", Value::Bool(settings.strict)),
            ("SupportingFiles", strings(&settings.supporting_files)?),
            ("TestResults", strings(&settings.test_results)?),
            (
                "CodeCoverageResults",
                strings(&settings.code_coverage_results)?,
            ),
        ]),
        Some(BuiltInBuildTask::Mex(settings)) => fields.extend([
            ("SourceFiles", strings(&settings.source_files)?),
            ("OutputFolder", text(&settings.output_folder)),
            ("Filename", text(&settings.filename)),
            ("Options", strings(&settings.options)?),
            ("MexFile", text(&settings.mex_file)),
        ]),
        Some(BuiltInBuildTask::Pcode(settings)) => fields.extend([
            ("Source", strings(&settings.source)?),
            ("OutputFolder", text(&settings.output_folder)),
            ("Algorithm", text(&settings.algorithm)),
            (
                "PreserveSourceFolder",
                Value::Bool(settings.preserve_source_folder),
            ),
            ("PcodeFiles", strings(&settings.pcode_files)?),
        ]),
    }
    Ok(record(fields))
}

impl RuntimeContext {
    /// The portable descriptor of task `task` of `plan` for a pool worker.
    /// Every action must be a function reference into the selected BuildFile.
    pub fn build_task_worker_descriptor(
        &self,
        plan: BuildPlanSnapshot<'_>,
        task: usize,
    ) -> BuiltinResult<RootedValue> {
        if task >= plan.tasks.len() {
            return Err(invalid("build task is absent from the selected plan"));
        }
        let mut tasks = Vec::with_capacity(plan.tasks.len());
        for record_in in plan.tasks {
            check_cancellation(self)?;
            let mut actions = Vec::with_capacity(record_in.actions.len());
            for action in record_in.actions {
                build_task_callback_key(action)
                    .ok_or_else(|| invalid("Task actions require admitted local callables"))?;
                actions.push((**action).clone());
            }
            let declared = record_in.incremental.cloned().unwrap_or_default();
            tasks.push(record(vec![
                ("Name", text(record_in.name)),
                ("Description", text(record_in.description)),
                ("Dependencies", string_row(record_in.dependencies)?),
                ("Actions", cell_row(actions)?),
                ("Inputs", strings(&declared.inputs)?),
                ("Outputs", strings(&declared.outputs)?),
                ("DisableIncremental", Value::Bool(declared.disabled)),
                ("Builtin", builtin_descriptor(record_in.builtin)?),
            ]));
        }
        let descriptor = record(vec![
            ("RootFolder", text(plan.root_folder)),
            ("DefaultTasks", string_row(plan.defaults)?),
            ("Tasks", cell_row(tasks)?),
            ("Task", Value::Num((task + 1) as f64)),
        ]);
        RootedValue::in_context(descriptor, self)
    }
}

/// One task of a decoded descriptor, owning its values.
struct WorkerTask {
    name: String,
    description: String,
    dependencies: Vec<String>,
    actions: Vec<Value>,
    incremental: BuildTaskIncremental,
    builtin: Option<BuiltInBuildTask>,
}

fn field<'a>(record: &'a Value, name: &str) -> BuiltinResult<&'a Value> {
    match record {
        Value::Struct(record) => record.fields.get(name),
        _ => None,
    }
    .ok_or_else(|| invalid(format!("worker task descriptor has no {name} field")))
}

fn field_text(record: &Value, name: &str) -> BuiltinResult<String> {
    string_scalar(field(record, name)?)
        .map(str::to_owned)
        .ok_or_else(|| invalid(format!("worker task descriptor {name} must be text")))
}

fn field_strings(record: &Value, name: &str) -> BuiltinResult<Vec<String>> {
    decode_task_names(field(record, name)?, name)
}

fn field_number(record: &Value, name: &str) -> BuiltinResult<f64> {
    match field(record, name)? {
        Value::Num(value) => Ok(*value),
        _ => Err(invalid(format!(
            "worker task descriptor {name} must be a number"
        ))),
    }
}

fn field_cell<'a>(record: &'a Value, name: &str) -> BuiltinResult<&'a [Value]> {
    match field(record, name)? {
        Value::Cell(cell) => Ok(cell.data()),
        _ => Err(invalid(format!(
            "worker task descriptor {name} must be a cell"
        ))),
    }
}

fn decode_builtin(record: &Value) -> BuiltinResult<Option<BuiltInBuildTask>> {
    let class = field_text(record, "Class")?;
    let include = || logical(field(record, "IncludeSubfolders")?, "IncludeSubfolders");
    // TestTask verbosity levels travel as 0-4, or -1 for the runner default.
    let level = |name: &str| -> BuiltinResult<Option<u8>> {
        let level = field_number(record, name)?;
        Ok((level >= 0.0).then_some(level as u8))
    };
    Ok(Some(match class.as_str() {
        "" => return Ok(None),
        name if name == super::builtin_tasks::CLEAN.display_name() => BuiltInBuildTask::Clean,
        name if name == super::builtin_tasks::CODE_ISSUES.display_name() => {
            BuiltInBuildTask::CodeIssues(CodeIssuesTaskSettings {
                source_files: field_strings(record, "SourceFiles")?,
                include_subfolders: include()?,
                error_threshold: field_number(record, "ErrorThreshold")?,
                warning_threshold: field_number(record, "WarningThreshold")?,
                info_threshold: field_number(record, "InfoThreshold")?,
                configuration: field_text(record, "Configuration")?,
                results: field_strings(record, "Results")?,
            })
        }
        name if name == super::builtin_tasks::TEST.display_name() => {
            BuiltInBuildTask::Test(TestTaskSettings {
                tests: field_strings(record, "Tests")?,
                source_files: field_strings(record, "SourceFiles")?,
                include_subfolders: include()?,
                tags: field_strings(record, "Tag")?,
                selector: match field_text(record, "Selector")?.as_str() {
                    "" => None,
                    json => Some(serde_json::from_str(json).map_err(|error| {
                        invalid(format!("invalid TestTask Selector descriptor: {error}"))
                    })?),
                },
                output_detail: level("OutputDetail")?,
                logging_level: level("LoggingLevel")?,
                strict: logical(field(record, "Strict")?, "Strict")?,
                supporting_files: field_strings(record, "SupportingFiles")?,
                test_results: field_strings(record, "TestResults")?,
                code_coverage_results: field_strings(record, "CodeCoverageResults")?,
            })
        }
        name if name == super::builtin_tasks::MEX.display_name() => {
            BuiltInBuildTask::Mex(MexTaskSettings {
                source_files: field_strings(record, "SourceFiles")?,
                output_folder: field_text(record, "OutputFolder")?,
                filename: field_text(record, "Filename")?,
                options: field_strings(record, "Options")?,
                mex_file: field_text(record, "MexFile")?,
            })
        }
        name if name == super::builtin_tasks::PCODE.display_name() => {
            BuiltInBuildTask::Pcode(PcodeTaskSettings {
                source: field_strings(record, "Source")?,
                output_folder: field_text(record, "OutputFolder")?,
                algorithm: field_text(record, "Algorithm")?,
                preserve_source_folder: logical(
                    field(record, "PreserveSourceFolder")?,
                    "PreserveSourceFolder",
                )?,
                pcode_files: field_strings(record, "PcodeFiles")?,
            })
        }
        other => {
            return Err(invalid(format!(
                "worker task descriptor names an unknown built-in task class {other}"
            )))
        }
    }))
}

fn decode_task(record: &Value) -> BuiltinResult<WorkerTask> {
    let disabled = match field(record, "DisableIncremental")? {
        Value::Bool(disabled) => *disabled,
        _ => {
            return Err(invalid(
                "worker task descriptor DisableIncremental must be logical",
            ))
        }
    };
    Ok(WorkerTask {
        name: field_text(record, "Name")?,
        description: field_text(record, "Description")?,
        dependencies: field_strings(record, "Dependencies")?,
        actions: field_cell(record, "Actions")?.to_vec(),
        incremental: BuildTaskIncremental {
            inputs: field_strings(record, "Inputs")?,
            outputs: field_strings(record, "Outputs")?,
            disabled,
        },
        builtin: decode_builtin(field(record, "Builtin")?)?,
    })
}

fn call_error(error: CallableCallError) -> RuntimeError {
    match error {
        CallableCallError::Runtime(error) => error,
        CallableCallError::UndefinedExternal { identity } => {
            crate::build_runtime_error(crate::call::identity::undefined_callable_message(&identity))
                .with_identifier("RunMat:UndefinedFunction")
                .build()
        }
        CallableCallError::SemanticUnavailable { function, .. } => invalid(format!(
            "task action {function} is unavailable on the worker"
        )),
    }
}

/// Worker side of `buildtool -parallel`: rebuild the Plan and TaskContext
/// from `descriptor` and call action `action` (1-based) of the selected task
/// with the context followed by `arguments`.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) async fn run_worker_task_action(
    runtime: &RuntimeContext,
    descriptor: &Value,
    action: &Value,
    arguments: &[Value],
) -> BuiltinResult<()> {
    let tasks = field_cell(descriptor, "Tasks")?
        .iter()
        .map(decode_task)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let selected = field_number(descriptor, "Task")?;
    let task = (selected.fract() == 0.0 && selected >= 1.0 && selected <= tasks.len() as f64)
        .then(|| selected as usize - 1)
        .ok_or_else(|| invalid("worker task descriptor selects no task"))?;
    let action = match action {
        Value::Num(index) if index.fract() == 0.0 && *index >= 1.0 => *index as usize - 1,
        _ => return Err(invalid("worker task action must be a positive integer")),
    };
    let callback = tasks[task]
        .actions
        .get(action)
        .cloned()
        .ok_or_else(|| invalid("worker task action is absent from the selected task"))?;
    let root = field_text(descriptor, "RootFolder")?;
    let defaults = field_strings(descriptor, "DefaultTasks")?;
    let defaults = defaults.iter().map(String::as_str).collect::<Vec<_>>();
    let dependencies = tasks
        .iter()
        .map(|task| {
            task.dependencies
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let actions = tasks
        .iter()
        .map(|task| task.actions.iter().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let snapshots = tasks
        .iter()
        .zip(&dependencies)
        .zip(&actions)
        .map(|((task, dependencies), actions)| BuildTaskSnapshot {
            name: &task.name,
            description: &task.description,
            dependencies,
            actions,
            incremental: Some(&task.incremental),
            builtin: task.builtin.as_ref(),
        })
        .collect::<Vec<_>>();
    let context = {
        let plan = runtime.materialize_build_plan(BuildPlanSnapshot {
            root_folder: &root,
            defaults: &defaults,
            tasks: &snapshots,
            project: BuildPlanProjectProjection::Unavailable,
        })?;
        runtime.task_context_handle(&plan, task)?
    };
    let callable = MappedCallable::parse(callback).map_err(|_| {
        invalid("worker task action is not a function reference into the BuildFile")
    })?;
    let mut values = Vec::with_capacity(arguments.len() + 1);
    values.push(context.value().clone());
    values.extend(arguments.iter().cloned());
    // Task actions run in the plan root folder, as on the client
    // (`buildtool` runs serial actions in the BuildFile folder). The worker
    // enters the root for this call and returns to its previous folder.
    let previous = runmat_filesystem::current_dir().ok();
    runmat_filesystem::set_current_dir_async(&root)
        .await
        .map_err(|error| invalid(format!("cannot enter plan root folder {root}: {error}")))?;
    let result = callable
        .invoke_with_outputs_in_context(Some(runtime), &values, 0)
        .await
        .map_err(call_error);
    if let Some(previous) = previous {
        let _ = runmat_filesystem::set_current_dir_async(&previous).await;
    }
    result?;
    Ok(())
}
