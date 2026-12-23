use crate::{
    build_runtime_error,
    call::BuiltinArguments,
    context::{BuildPlanProjectProjection, RuntimeContext, StandaloneBuildPlanLocation},
    execution::RootedValue,
    BuiltinResult,
};
use runmat_types::EffectKind;
use runmat_value::Value;

use crate::object::indexing::{
    parse_standard_substruct_with_context, ObjectIndexComponent, ObjectIndexKind,
    ObjectIndexSelector, ObjectSubscript, ObjectSubscriptPath,
};
use crate::object::protocol::{self, ObjectAccessContext, SubscriptReadRequest};

mod plot;
mod run_options;
mod worker;

#[runmat_macros::runtime_builtin(
    name = "buildplan",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn buildplan_builtin(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if arguments.len() > 1
        || arguments
            .first()
            .is_some_and(|value| !matches!(value, Value::Cell(_)))
    {
        return Err(error(
            "RunMat:buildplan:InvalidInput",
            "buildplan expects no input or a cell vector of local BuildFile function handles",
        ));
    }
    let context = runtime.as_ref().ok_or_else(required)?;
    let program = context.service_ports().require_program("buildplan").ok();
    if let Some(program) = program {
        if let Some(plan) = program.author_build_plan(context, arguments.first())? {
            return Ok(plan);
        }
    }
    if !arguments.is_empty() {
        return Err(required());
    }
    context
        .service_ports()
        .require_selected_local_effect(EffectKind::EnvironmentRead)?;
    let inspect = program
        .filter(|_| {
            context
                .service_ports()
                .require_selected_local_effect(EffectKind::FilesystemRead)
                .is_ok()
        })
        .and_then(|program| program.inspect_standalone_build_plan(context.clone()));
    let StandaloneBuildPlanLocation { root, project } = match inspect {
        Some(inspect) => inspect.await?,
        None => {
            let _scope = context.enter();
            let root = runmat_filesystem::current_dir().map_err(|source| {
                build_runtime_error(format!("cannot read the Plan root folder: {source}"))
                    .with_identifier("RunMat:buildplan:RootFolderUnavailable")
                    .with_builtin("buildplan")
                    .build()
            })?;
            StandaloneBuildPlanLocation {
                root,
                project: BuildPlanProjectProjection::Unavailable,
            }
        }
    };
    context.empty_build_plan_at(
        root.to_str().ok_or_else(|| {
            error(
                "RunMat:buildplan:RootFolderUnavailable",
                "the current folder is not valid UTF-8",
            )
        })?,
        project,
    )
}

fn required() -> crate::RuntimeError {
    error(
        "RunMat:buildplan:BuildFileRequired",
        "buildplan requires an active selected BuildFile",
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.load",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn plan_load(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let runtime = plan_method_context(runtime)?;
    validate_plan_method_outputs(requested_outputs)?;
    let invalid = || {
        error(
            "RunMat:buildplan:InvalidLoadInput",
            "Plan.load accepts no input or one nonempty string scalar or character vector",
        )
    };
    let path = match arguments.len() {
        0 => None,
        1 => Some(std::path::PathBuf::from(
            value_text_scalar_string(arguments.first().ok_or_else(invalid)?)
                .filter(|value| !value.is_empty())
                .ok_or_else(invalid)?,
        )),
        _ => return Err(invalid()),
    };
    let service = runtime
        .service_ports()
        .require_program("Plan.load")
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    service.load_build_plan(runtime.clone(), path)?.await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.run",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn plan_run(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = plan_method_context(runtime)?;
    validate_plan_method_outputs(requested_outputs)?;
    let Some(plan @ Value::Object(object)) = arguments.first() else {
        return Err(error(
            "RunMat:buildplan:InvalidRunInput",
            "Plan.run requires a scalar Plan",
        ));
    };
    if !object.is_class(runmat_types::standard::BUILD_PLAN) {
        return Err(error(
            "RunMat:buildplan:InvalidRunInput",
            "Plan.run requires a scalar Plan",
        ));
    }
    let (selected, options) = run_options::parse(&arguments, &runtime)?;
    let service = runtime
        .service_ports()
        .require_program("Plan.run")
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    service
        .run_build_plan(runtime.clone(), plan, selected, options)?
        .await
}

fn validate_plan_method_outputs(count: Option<usize>) -> BuiltinResult<()> {
    if count.is_some_and(|count| count > 1) {
        return Err(error(
            "RunMat:buildplan:TooManyOutputs",
            "Plan methods return one value",
        ));
    }
    Ok(())
}

fn plan_method_context(runtime: Option<RuntimeContext>) -> BuiltinResult<RuntimeContext> {
    let runtime = runtime.ok_or_else(|| {
        error(
            "RunMat:BuildTool:ActiveInterpreter",
            "Plan methods require a selected foreground interpreter",
        )
    })?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(&runtime),
        "selected Plan methods",
        "Plan methods require unrestricted workspace",
    )?;
    Ok(runtime)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.project.Project.isLoaded",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn matlab_project_is_loaded(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let required = || {
        build_runtime_error("isLoaded requires a live selected Project inspection")
            .with_identifier("RunMat:buildplan:ProjectUnavailable")
            .with_builtin("matlab.project.Project.isLoaded")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    };
    let runtime = runtime.as_ref().ok_or_else(required)?;
    let Some(Value::HandleObject(receiver)) = arguments.first().filter(|_| arguments.len() == 1)
    else {
        return Err(required());
    };
    RootedValue::in_context(
        Value::Bool(runtime.matlab_project_inspection_loaded(receiver)?),
        runtime,
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Task",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn buildtool_task(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "Task construction",
        "Task options require unrestricted workspace",
    )?;
    if !arguments.len().is_multiple_of(2) {
        return Err(invalid_task_options());
    }
    let mut description = None;
    let mut dependencies = None;
    let mut action = None;
    let mut inputs = None;
    let mut outputs = None;
    let mut disabled = None;
    let mut values = arguments.iter();
    while let Some(name) = values.next() {
        let name = value_text_scalar_string(name).ok_or_else(invalid_task_options)?;
        let value = values.next().ok_or_else(invalid_task_options)?;
        if name.eq_ignore_ascii_case("Description") && description.is_none() {
            description = Some(value_text_scalar_string(value).ok_or_else(invalid_task_options)?);
        } else if name.eq_ignore_ascii_case("Dependencies") && dependencies.is_none() {
            dependencies = Some(value);
        } else if name.eq_ignore_ascii_case("Actions") && action.is_none() {
            action = Some(value);
        } else if name.eq_ignore_ascii_case("Inputs") && inputs.is_none() {
            inputs = Some(crate::context::decode_file_patterns(value, "Inputs")?);
        } else if name.eq_ignore_ascii_case("Outputs") && outputs.is_none() {
            outputs = Some(crate::context::decode_file_patterns(value, "Outputs")?);
        } else if name.eq_ignore_ascii_case("DisableIncremental") && disabled.is_none() {
            disabled = Some(crate::context::decode_disable_incremental(value)?);
        } else {
            return Err(invalid_task_options());
        }
    }
    let retained = action
        .map(|value| retain_task_actions(runtime, value))
        .transpose()?
        .unwrap_or_default();
    runtime.construct_selected_task(
        &retained,
        description.as_deref().unwrap_or_default(),
        dependencies,
        &crate::context::BuildTaskIncremental {
            inputs: inputs.unwrap_or_default(),
            outputs: outputs.unwrap_or_default(),
            disabled: disabled.unwrap_or(false),
        },
        None,
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.TaskGroup",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn buildtool_task_group(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "TaskGroup construction",
        "TaskGroup values require unrestricted workspace",
    )?;
    let invalid_options = || {
        error(
            "RunMat:buildplan:InvalidTaskGroupOptions",
            "TaskGroup(tasks) accepts the options TaskNames, Description and Dependencies",
        )
    };
    let values = arguments.view();
    let tasks = values.first().ok_or_else(|| {
        error(
            "RunMat:buildplan:InvalidTaskGroupOptions",
            "TaskGroup requires a row vector of matlab.buildtool.Task values",
        )
    })?;
    let mut names = None;
    let mut description = None;
    let mut dependencies = None;
    let options = runmat_builtins::builtin_catalog_entry_by_name("matlab.buildtool.TaskGroup")
        .and_then(|entry| entry.descriptor.option_names(1, values.len()))
        .ok_or_else(invalid_options)?;
    for index in options {
        let name = value_text_scalar_string(&values[index]).ok_or_else(invalid_options)?;
        let value = &values[index + 1];
        if name.eq_ignore_ascii_case("TaskNames") && names.is_none() {
            names = Some(crate::context::decode_task_names(value, "TaskNames")?);
        } else if name.eq_ignore_ascii_case("Description") && description.is_none() {
            description = Some(value_text_scalar_string(value).ok_or_else(invalid_options)?);
        } else if name.eq_ignore_ascii_case("Dependencies") && dependencies.is_none() {
            dependencies = Some(value);
        } else {
            return Err(invalid_options());
        }
    }
    crate::context::construct_task_group(
        runtime,
        tasks,
        names,
        description.as_deref().unwrap_or_default(),
        dependencies,
    )
}

/// Construct a task of a built-in class. Its action is selected by the class,
/// so it holds no callable.
fn builtin_task(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
    class: &str,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    let values = arguments.iter().cloned().collect::<Vec<_>>();
    let (task, description, dependencies) =
        crate::context::parse_builtin_task_constructor(class, &values)?;
    runtime.construct_selected_task(
        &[],
        description.as_deref().unwrap_or(task.default_description()),
        dependencies,
        &task.declared_incremental(),
        Some(&task),
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.tasks.CleanTask",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn buildtool_clean_task(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    builtin_task(runtime, arguments, "CleanTask")
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.tasks.CodeIssuesTask",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn buildtool_code_issues_task(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    builtin_task(runtime, arguments, "CodeIssuesTask")
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.tasks.TestTask",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
fn buildtool_test_task(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    builtin_task(runtime, arguments, "TestTask")
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.tasks.PcodeTask",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn buildtool_pcode_task(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    let values = arguments.iter().cloned().collect::<Vec<_>>();
    let (mut task, description, dependencies) =
        crate::context::parse_builtin_task_constructor("PcodeTask", &values)?;
    if let crate::context::BuiltInBuildTask::Pcode(settings) = &mut task {
        settings.pcode_files = crate::context::planned_pcode_files(settings).await?;
    }
    runtime.construct_selected_task(
        &[],
        description.as_deref().unwrap_or(task.default_description()),
        dependencies,
        &task.declared_incremental(),
        Some(&task),
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.tasks.MexTask",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn buildtool_mex_task(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    let values = arguments.iter().cloned().collect::<Vec<_>>();
    let filename_given = values.iter().skip(2).step_by(2).any(|name| {
        crate::builtins::common::validation::value_text_scalar_string(name)
            .is_some_and(|name| name.eq_ignore_ascii_case("Filename"))
    });
    let (mut task, description, dependencies) =
        crate::context::parse_builtin_task_constructor("MexTask", &values)?;
    if let crate::context::BuiltInBuildTask::Mex(settings) = &mut task {
        crate::context::complete_mex_settings(settings, filename_given).await?;
    }
    runtime.construct_selected_task(
        &[],
        description.as_deref().unwrap_or(task.default_description()),
        dependencies,
        &task.declared_incremental(),
        Some(&task),
    )
}

/// `task = addCodeCoverage(task, results, Metrics=metrics)` (TestTask
/// method): the task with more CodeCoverageResults files.
#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.tasks.TestTask.addCodeCoverage",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn buildtool_test_task_add_code_coverage(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    let values = arguments.iter().cloned().collect::<Vec<_>>();
    crate::context::add_test_task_code_coverage(runtime, &values)
}

/// `MexTask.forEachFile(sourceFiles, outputFolder, CommonSourceFiles=,
/// Options=, Dependencies=, Description=)` (R2026a): a TaskGroup with one
/// MexTask per source file, named and built after that file.
#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.tasks.MexTask.forEachFile",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn buildtool_mex_task_for_each_file(
    runtime: Option<RuntimeContext>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "TaskGroup construction",
        "TaskGroup values require unrestricted workspace",
    )?;
    let invalid = || {
        error(
            "RunMat:buildplan:InvalidBuiltinTask",
            "MexTask.forEachFile(sourceFiles, outputFolder) accepts the options CommonSourceFiles, Options, Dependencies and Description",
        )
    };
    let values = arguments.iter().cloned().collect::<Vec<_>>();
    let option_names = runmat_builtins::builtin_catalog_entry_by_name(
        "matlab.buildtool.tasks.MexTask.forEachFile",
    )
    .and_then(|entry| entry.descriptor.option_names(2, values.len()))
    .ok_or_else(invalid)?;
    let mut common = Vec::new();
    let mut options = None;
    let mut dependencies = None;
    let mut description = None;
    for index in option_names {
        let pair = &values[index..index + 2];
        let name = value_text_scalar_string(&pair[0]).ok_or_else(invalid)?;
        if name.eq_ignore_ascii_case("CommonSourceFiles") && common.is_empty() {
            common = crate::context::decode_file_patterns(&pair[1], "CommonSourceFiles")?;
        } else if name.eq_ignore_ascii_case("Options") && options.is_none() {
            options = Some(pair[1].clone());
        } else if name.eq_ignore_ascii_case("Dependencies") && dependencies.is_none() {
            dependencies = Some(&pair[1]);
        } else if name.eq_ignore_ascii_case("Description") && description.is_none() {
            description = Some(value_text_scalar_string(&pair[1]).ok_or_else(invalid)?);
        } else {
            return Err(invalid());
        }
    }
    let mut files = Vec::new();
    for item in crate::context::decode_file_patterns(&values[0], "SourceFiles")? {
        if item.contains(['*', '?']) {
            files.extend(
                crate::context::expand_file_patterns(std::path::Path::new(""), &[item])
                    .await
                    .into_iter()
                    .map(|path| path.to_string_lossy().into_owned()),
            );
        } else {
            files.push(item);
        }
    }
    let mut names = Vec::with_capacity(files.len());
    let mut tasks = Vec::with_capacity(files.len());
    for file in files {
        let stem = std::path::Path::new(&file)
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .ok_or_else(invalid)?;
        let mut sources = vec![file];
        sources.extend(common.iter().cloned());
        let count = sources.len();
        let mut task_arguments = vec![
            Value::StringArray(
                runmat_value::StringArray::new(sources, vec![1, count]).map_err(|_| invalid())?,
            ),
            values[1].clone(),
            Value::string("Description"),
            Value::string(format!("Build {stem} MEX file")),
        ];
        if let Some(options) = &options {
            task_arguments.extend([Value::string("Options"), options.clone()]);
        }
        let (mut task, task_description, task_dependencies) =
            crate::context::parse_builtin_task_constructor("MexTask", &task_arguments)?;
        if let crate::context::BuiltInBuildTask::Mex(settings) = &mut task {
            crate::context::complete_mex_settings(settings, false).await?;
        }
        tasks.push(
            runtime.construct_selected_task(
                &[],
                task_description
                    .as_deref()
                    .unwrap_or(task.default_description()),
                task_dependencies,
                &task.declared_incremental(),
                Some(&task),
            )?,
        );
        names.push(stem);
    }
    crate::context::construct_task_group_members(
        runtime,
        tasks.iter().map(|task| task.value()).collect(),
        Some(names),
        description.as_deref().unwrap_or("Build MEX files"),
        dependencies,
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.files",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn plan_files(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = plan_method_context(runtime)?;
    validate_plan_method_outputs(requested_outputs)?;
    let (Some(plan), Some(paths), 2) = (arguments.first(), arguments.get(1), arguments.len())
    else {
        return Err(error(
            "RunMat:buildplan:InvalidFilesInput",
            "files requires a Plan and the paths of files and folders",
        ));
    };
    crate::context::plan_file_collection(&runtime, plan, paths)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.io.FileCollection.paths",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn file_collection_paths(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let _ = runtime;
    validate_plan_method_outputs(requested_outputs)?;
    let (Some(collection), 1) = (arguments.first(), arguments.len()) else {
        return Err(error(
            "RunMat:buildplan:InvalidFileCollection",
            "paths requires one FileCollection",
        ));
    };
    collection_paths(collection).await
}

/// Expand a collection's patterns through the selected filesystem now.
async fn collection_paths(collection: &Value) -> BuiltinResult<RootedValue> {
    let (patterns, root) = crate::context::file_collection_parts(collection)?;
    let root = std::path::Path::new(&root);
    // A relative pattern lists its paths relative to the collection root,
    // as the caller wrote them (`files(plan, "src/*.m").paths` gives
    // "src/a.m"); an absolute pattern lists absolute paths.
    let mut names = Vec::new();
    for pattern in &patterns {
        let relative = !std::path::Path::new(pattern).is_absolute();
        for path in crate::context::expand_file_patterns(root, std::slice::from_ref(pattern)).await
        {
            let shown = match path.strip_prefix(root) {
                Ok(inner) if relative && !root.as_os_str().is_empty() => inner,
                _ => path.as_path(),
            };
            let shown = shown.to_string_lossy().into_owned();
            if !names.contains(&shown) {
                names.push(shown);
            }
        }
    }
    let count = names.len();
    let array = runmat_value::StringArray::new(names, vec![1, count])
        .map_err(|message| crate::build_runtime_error(message).build())?;
    RootedValue::new(Value::StringArray(array)).map_err(|error| error.into_runtime_error())
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.io.FileCollection.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn file_collection_subsref(
    runtime: Option<RuntimeContext>,
    collection: Value,
    subscripts: Value,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    let path = parse_standard_substruct_with_context(Some(runtime), &subscripts)?;
    protocol::execute_owned_subsref_in_context(
        runtime,
        collection,
        path,
        |collection, step| async move {
            match step.selector() {
                ObjectIndexSelector::Member(name) if name.as_str() == "paths" => {
                    collection_paths(&collection).await
                }
                _ => Err(error(
                    "RunMat:buildplan:InvalidFileCollection",
                    "a FileCollection supports fc.paths, paths(fc) and replace(fc, old, new)",
                )),
            }
        },
        None,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.io.FileCollection.replace",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn file_collection_replace(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let runtime = plan_method_context(runtime)?;
    validate_plan_method_outputs(requested_outputs)?;
    let (Some(collection), Some(old), Some(new), 3) = (
        arguments.first(),
        arguments.get(1),
        arguments.get(2),
        arguments.len(),
    ) else {
        return Err(error(
            "RunMat:buildplan:InvalidFileCollection",
            "replace requires a FileCollection, the text to replace and its replacement",
        ));
    };
    let (Some(old), Some(new)) = (value_text_scalar_string(old), value_text_scalar_string(new))
    else {
        return Err(error(
            "RunMat:buildplan:InvalidFileCollection",
            "replace requires text scalars for the old and new text",
        ));
    };
    let (patterns, root) = crate::context::file_collection_parts(collection)?;
    let replaced = patterns
        .iter()
        .map(|pattern| pattern.replace(&old, &new))
        .collect::<Vec<_>>();
    crate::context::new_file_collection(&runtime, &root, &replaced)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.io.FileCollection.fromPaths",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn file_collection_from_paths(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = plan_method_context(runtime)?;
    validate_plan_method_outputs(requested_outputs)?;
    let (Some(paths), 1) = (arguments.first(), arguments.len()) else {
        return Err(error(
            "RunMat:buildplan:InvalidFileCollection",
            "fromPaths requires the paths of files and folders",
        ));
    };
    let patterns = crate::context::decode_file_patterns(paths, "paths")?;
    crate::context::new_file_collection(&runtime, "", &patterns)
}

fn retain_task_actions(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<Vec<RootedValue>> {
    let actions = crate::context::task_action_inputs(runtime, value)?;
    admit_task_actions(runtime, &actions)
}

fn admit_task_actions(
    runtime: &RuntimeContext,
    actions: &[&Value],
) -> BuiltinResult<Vec<RootedValue>> {
    if actions.is_empty() {
        return Ok(Vec::new());
    }
    let service = runtime
        .service_ports()
        .require_program("admit Task actions")
        .map_err(|_| required())?;
    service.admit_build_task_actions(runtime, actions)
}

fn invalid_task_options() -> crate::RuntimeError {
    error(
        "RunMat:buildplan:InvalidTaskOptions",
        "Task accepts one each of Description, Dependencies, Actions, Inputs, Outputs and DisableIncremental as name-value pairs",
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn plan_subsref(
    runtime: Option<RuntimeContext>,
    plan: Value,
    subscripts: Value,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::validate_plan_index_receiver(runtime, &plan)?;
    let path = parse_standard_substruct_with_context(Some(runtime), &subscripts)?;
    protocol::execute_owned_subsref_in_context(
        runtime,
        plan,
        path,
        |plan, step| read_plan_first(runtime, plan, step),
        None,
    )
    .await
}

async fn read_plan_first(
    runtime: &RuntimeContext,
    plan: Value,
    step: ObjectSubscript,
) -> BuiltinResult<RootedValue> {
    match step.kind() {
        ObjectIndexKind::Member => {
            let member = ObjectSubscriptPath::single_in_context(Some(runtime), step)?;
            let request = SubscriptReadRequest::require_single(ObjectAccessContext::default());
            protocol::read_builtin_subscript_path(Some(runtime), plan, member, request)
                .await?
                .try_into_single()
        }
        ObjectIndexKind::Paren => {
            let name = plan_key(&step)?;
            crate::context::plan_named_task(runtime, &plan, name)
        }
        ObjectIndexKind::Brace => Err(invalid_key()),
    }
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Plan.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn plan_subsasgn(
    runtime: Option<RuntimeContext>,
    plan: Value,
    subscripts: Value,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::validate_plan_index_receiver(runtime, &plan)?;
    let path = parse_standard_substruct_with_context(Some(runtime), &subscripts)?;
    let first = path.steps().first().ok_or_else(invalid_key)?;
    match first.kind() {
        ObjectIndexKind::Paren => {
            protocol::execute_owned_subsasgn_in_context(
                runtime,
                plan,
                path,
                vec![rhs],
                |plan, step| read_plan_first(runtime, plan, step),
                |plan, step, values| write_named_task(runtime, plan, step, values),
                None,
            )
            .await
        }
        ObjectIndexKind::Member => {
            let original = if matches!(&plan, Value::Object(plan) if plan.loaded_build_plan_lease().is_some())
            {
                Some(RootedValue::in_context(plan.clone(), runtime)?)
            } else {
                None
            };
            let proposal = protocol::assign_builtin_subscript_path(
                Some(runtime),
                plan,
                path,
                vec![rhs],
                ObjectAccessContext::default(),
            )
            .await?;
            let proposal = crate::context::normalize_plan_default_tasks(runtime, proposal.value())?;
            if let Some(original) = original {
                validate_plan_proposal(runtime, original.value(), proposal.value())?;
            }
            Ok(proposal)
        }
        ObjectIndexKind::Brace => Err(invalid_key()),
    }
}

async fn write_named_task(
    runtime: &RuntimeContext,
    plan: Value,
    step: ObjectSubscript,
    values: Vec<Value>,
) -> BuiltinResult<RootedValue> {
    let key = plan_key(&step)?;
    let [rhs] = values.as_slice() else {
        return Err(error(
            "RunMat:buildplan:InvalidTaskAssignment",
            "assign a single selected Task value",
        ));
    };
    let proposal = crate::context::propose_named_task(runtime, &plan, key, rhs)?;
    validate_plan_proposal(runtime, &plan, proposal.value())?;
    Ok(proposal)
}

fn validate_plan_proposal(
    runtime: &RuntimeContext,
    plan: &Value,
    proposal: &Value,
) -> BuiltinResult<()> {
    let validated_by_build_file = match runtime.service_ports().require_program("edit build plan") {
        Ok(service) => service.validate_build_plan_edit(runtime, plan, proposal)?,
        Err(_) => false,
    };
    if !validated_by_build_file {
        crate::context::validate_detached_build_plan_edit(runtime, plan, proposal)?;
    }
    Ok(())
}

#[runmat_macros::runtime_builtin(
    name = "matlab.buildtool.Task.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::buildplan"
)]
async fn task_subsasgn(
    runtime: Option<RuntimeContext>,
    task: Value,
    subscripts: Value,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref().ok_or_else(required)?;
    crate::context::validate_task_index_receiver(runtime, &task)?;
    let path = parse_standard_substruct_with_context(Some(runtime), &subscripts)?;
    if !path
        .steps()
        .first()
        .is_some_and(|step| step.kind() == ObjectIndexKind::Member)
    {
        return Err(error(
            "RunMat:buildplan:TaskPropertyRequired",
            "edit a selected Task through a writable property",
        ));
    }
    if matches!(path.steps()[0].selector(), ObjectIndexSelector::Member(name) if name.as_str() == "Actions")
    {
        if path.steps().len() == 1 {
            let actions = retain_task_actions(runtime, &rhs)?;
            return crate::context::replace_task_actions(runtime, &task, &actions);
        }
        return edit_indexed_task_action(runtime, &task, path.steps(), &rhs).await;
    }
    let proposal = protocol::assign_builtin_subscript_path(
        Some(runtime),
        task,
        path,
        vec![rhs],
        ObjectAccessContext::default(),
    )
    .await?;
    crate::context::normalize_task_edit(runtime, proposal.value(), None)
}

async fn edit_indexed_task_action(
    runtime: &RuntimeContext,
    task: &Value,
    path: &[ObjectSubscript],
    rhs: &Value,
) -> BuiltinResult<RootedValue> {
    use crate::indexing::selectors::{index_scalar_from_value_in_context, IndexScalar};

    let invalid = || {
        error(
        "RunMat:buildplan:InvalidActionSubscript",
        "replace one Task action or append at the next position using a positive integer scalar",
    )
    };
    let [_, step] = path else {
        return Err(invalid());
    };
    if step.kind() != ObjectIndexKind::Paren {
        return Err(invalid());
    }
    let index = match step.selector() {
        ObjectIndexSelector::ScalarIndices { indices } => {
            let [index] = indices.as_slice() else {
                return Err(invalid());
            };
            *index
        }
        ObjectIndexSelector::IndexValues { components } => {
            let [ObjectIndexComponent::Value(
                value @ (Value::Num(_) | Value::Int(_) | Value::Tensor(_)),
            )] = components.as_slice()
            else {
                return Err(invalid());
            };
            index_scalar_from_value_in_context(Some(runtime), value)
                .await?
                .and_then(IndexScalar::positive_usize)
                .ok_or_else(invalid)?
        }
        ObjectIndexSelector::Member(_) => return Err(invalid()),
    };
    let upper = crate::context::task_action_count(task)?
        .checked_add(1)
        .ok_or_else(invalid)?;
    if !(1..=upper).contains(&index) {
        return Err(invalid());
    }
    let inputs = crate::context::task_action_inputs(runtime, rhs)?;
    if inputs.len() != 1 {
        return Err(error(
            "RunMat:buildplan:InvalidTaskActions",
            "indexed assignment requires one Task action",
        ));
    }
    let actions = admit_task_actions(runtime, &inputs)?;
    let [action] = actions.as_slice() else {
        return Err(error(
            "RunMat:buildplan:InvalidTaskActions",
            "expected one admitted local Task action",
        ));
    };
    crate::context::replace_task_action_at(runtime, task, index, action)
}

fn plan_key(step: &ObjectSubscript) -> BuiltinResult<&str> {
    let ObjectIndexSelector::IndexValues { components } = step.selector() else {
        return Err(invalid_key());
    };
    let [ObjectIndexComponent::Value(key)] = components.as_slice() else {
        return Err(invalid_key());
    };
    let name = match key {
        Value::String(text) => text.as_str(),
        Value::StringArray(text) if text.data().len() == 1 && text.validate_layout().is_ok() => {
            text.data().first().and_then(|value| value.as_str())
        }
        _ => None,
    };
    name.filter(|name| !name.is_empty()).ok_or_else(invalid_key)
}

fn invalid_key() -> crate::RuntimeError {
    error(
        "RunMat:buildplan:InvalidTaskSubscript",
        "index a Plan with one nonempty task-name string scalar in parentheses",
    )
}

fn error(identifier: &'static str, message: &'static str) -> crate::RuntimeError {
    build_runtime_error(message)
        .with_identifier(identifier)
        .with_builtin("buildplan")
        .build()
}
