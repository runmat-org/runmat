//! Source-bound task declarations for a build file selected by a project host.
//!
//! This is the compiler-side input to plan construction. It does not grant
//! session authority to invoke a task or publish a language-level build plan.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use runmat_execution::{
    ExecutableEntrypointKind, FunctionBindingOrigin, LanguageCompatibilityMode,
};
use runmat_parser::{parse_with_function_help_profile, CompatMode, ParserOptions, Stmt};
use runmat_runtime::call::descriptor::RepeatableCallable;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::RootedValue;
use runmat_runtime::source_context::SelectedProgramSourceOwner;
use runmat_runtime::RuntimeError;
use runmat_static_analysis::project::composition::function_leaf_name;
use runmat_types::{FunctionId, FunctionKind, FunctionSourceRole, ProgramSourceId, Span};
use runmat_value::{BoundFunctionAuthority, LocalExport, Value};

use crate::ExecutableUnit;

mod incremental;
mod observation;
// The parallel driver serves the native buildtool frame, which the browser build omits.
#[cfg(not(target_arch = "wasm32"))]
mod parallel;
mod plan;
mod project;
pub(crate) use observation::SerialBuildReporting;
pub use observation::{BuildPlanRunReceipt, BuildTaskRunOutcome, BuildTaskRunReceipt};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use parallel::BuildTaskPlacement;
pub use plan::{
    BuildPlanConfiguration, BuildPlanError, BuildTaskDependencies, BuildTaskRef, ListedBuildTask,
    SelectedBuildPlan, SelectedBuildPlanAuthoring,
};
pub(crate) use project::probe as probe_build_project;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use project::probe_standalone_folder;
pub use project::{
    BuildProjectAssociation, BuildProjectDescriptor, BuildProjectLayout, BuildProjectProbeError,
};
pub use runmat_parser::build_tool::{BuildToolAction, BuildToolCommand};

/// The starter build file that `buildtool -init` writes: tasks built from
/// the `matlab.buildtool.tasks` classes.
pub const STARTER_BUILD_FILE: &str = "\
function plan = buildfile
import matlab.buildtool.tasks.*

plan = buildplan(localfunctions);

plan(\"clean\") = CleanTask;
plan(\"check\") = CodeIssuesTask;
plan(\"test\") = TestTask;

plan.DefaultTasks = [\"check\" \"test\"];
end
";

/// `buildtool -init`: create `buildfile.m` in the current folder unless one
/// is already there. Returns the created path.
#[cfg(not(target_arch = "wasm32"))]
pub async fn create_starter_build_file() -> Result<std::path::PathBuf, String> {
    let folder = runmat_filesystem::current_dir().map_err(|error| error.to_string())?;
    let path = folder.join("buildfile.m");
    match runmat_filesystem::atomic_create_new_async(&path, STARTER_BUILD_FILE).await {
        Ok(runmat_filesystem::AtomicCreateResult::Published { .. }) => Ok(path),
        Ok(runmat_filesystem::AtomicCreateResult::Existing(_)) => Err(format!(
            "A build file already exists in the current folder: {}",
            path.display()
        )),
        Err(error) => Err(format!("cannot create {}: {error}", path.display())),
    }
}

/// The foreground BuildFile command's result after successful execution.
pub enum BuildToolOutcome {
    Ran,
    Listed(Vec<BuildToolListedTask>),
}

pub struct BuildToolListedTask {
    pub name: String,
    pub description: String,
    /// A member of a task group, listed only by `buildtool -tasks all`.
    pub group_member: bool,
}

/// A task name and description authored by one immutable local callable.
/// The origin identifies source and code; the invoking session must separately
/// admit the original callable's live authority.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuildTaskDeclaration {
    name: String,
    description: Option<String>,
    origin: FunctionBindingOrigin,
}

impl BuildTaskDeclaration {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    pub fn origin(&self) -> FunctionBindingOrigin {
        self.origin
    }
}

/// Build-file compiler product selected by a host through its normal project
/// or explicit source policy. This projection does not discover or open files.
#[derive(Clone)]
pub struct SelectedBuildFile {
    executable: ExecutableUnit,
    primary: FunctionBindingOrigin,
    locals: HashMap<FunctionBindingOrigin, Option<usize>>,
    tasks: Vec<BuildTaskDeclaration>,
    captured: Option<Rc<BuildFileAccess>>,
}

struct BuildFileAccess {
    path: PathBuf,
    /// The BuildFile's folder in ordinary host spelling: the Plan's
    /// `RootFolder` and the folder tasks resolve relative paths against.
    /// On Windows `path` is canonical and carries the verbatim `\\?\`
    /// prefix, which wildcard expansion and external tools such as the C
    /// compiler do not accept.
    root: Option<PathBuf>,
    read_scope: runmat_filesystem::CapturedReadScope,
    project: BuildProjectAssociation,
}

/// Native host selection of a BuildFile before package resolution. It keeps
/// the bytes and filesystem that were selected, along with the issuing session.
#[cfg(not(target_arch = "wasm32"))]
pub struct SelectedBuildFileSource {
    pub(crate) path: PathBuf,
    pub(crate) text: String,
    pub(crate) filesystem: runmat_filesystem::CapturedReadScope,
    pub(crate) project: BuildProjectAssociation,
    pub(crate) session: runmat_runtime::context::RuntimeContextLocalId,
}

#[cfg(not(target_arch = "wasm32"))]
impl SelectedBuildFileSource {
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Observation issued alongside the retained BuildFile bytes, before
    /// compilation or installation of a RunMat package graph.
    pub fn project_association(&self) -> &BuildProjectAssociation {
        &self.project
    }
}

/// A selected build file's live task callables in caller-supplied order.
/// Retains source and callable leases; it cannot be reconstructed from a
/// serialized task name, function ID or portable origin.
pub struct AdmittedBuildTaskFunctions {
    tasks: Vec<AdmittedBuildTaskFunction>,
    source: SelectedProgramSourceOwner,
    build_file: FunctionBindingOrigin,
    captured: Option<Rc<BuildFileAccess>>,
}

impl AdmittedBuildTaskFunctions {
    pub fn tasks(&self) -> &[AdmittedBuildTaskFunction] {
        &self.tasks
    }

    pub fn source_is_live(&self) -> bool {
        self.source.is_live()
    }
}

#[derive(Clone)]
pub struct AdmittedBuildTaskFunction {
    declaration: BuildTaskDeclaration,
    callable: RepeatableCallable,
    callback: RootedValue,
}

impl AdmittedBuildTaskFunction {
    pub(crate) fn callback(&self) -> &RootedValue {
        &self.callback
    }
    pub fn declaration(&self) -> &BuildTaskDeclaration {
        &self.declaration
    }

    pub fn callable(&self) -> &RepeatableCallable {
        &self.callable
    }
}

impl SelectedBuildFile {
    pub(crate) fn admit_explicit_task_action(
        &self,
        runtime: &RuntimeContext,
        source: &SelectedProgramSourceOwner,
        registry: &runmat_vm::FunctionRegistry,
        value: &Value,
    ) -> Result<AdmittedBuildTaskFunction, RuntimeError> {
        self.check_selected(runtime, source)?;
        let authority = match value {
            Value::BoundFunctionHandle(handle) => Some(&handle.authority),
            Value::Closure(closure) => closure.binding.as_ref().map(|binding| &binding.authority),
            _ => None,
        }
        .filter(|authority| authority.admits_local(&source.session_lease()))
        .ok_or_else(|| {
            task_error(
                "Task actions require a live function or closure owned by the selected BuildFile",
            )
        })?;
        let authored_origin = authority
            .export_origin(&source.session_lease())
            .ok_or_else(|| task_error("Task action has no immutable selected source origin"))?;
        let callback = RootedValue::in_context(value.clone(), runtime)?;
        let (callable, function) = crate::executable::callback::select_owned(
            &self.executable,
            runtime,
            registry,
            callback.clone(),
        )?;
        let body = registry
            .get_current(function)
            .ok_or_else(|| task_error("selected Task action body is unavailable"))?;
        if authored_origin.program != self.primary.program
            || body.binding_origin != Some(authored_origin)
            || !matches!(
                body.source_role,
                FunctionSourceRole::Local
                    | FunctionSourceRole::Nested
                    | FunctionSourceRole::Anonymous
            )
            || body
                .selected_source_owner
                .as_ref()
                .is_none_or(|owner| !owner.same_issuance(source))
        {
            return Err(task_error(
                "Task action is not owned by this selected BuildFile",
            ));
        }
        self.check_selected(runtime, source)?;
        Ok(AdmittedBuildTaskFunction {
            declaration: BuildTaskDeclaration {
                name: String::new(),
                description: None,
                origin: authored_origin,
            },
            callable,
            callback,
        })
    }

    /// Project declarations from an already captured, compiled build file.
    /// A filename, an ambient `localfunctions` result or a replacement on the
    /// search path never chooses the primary function or any of its helpers.
    pub fn from_executable(executable: ExecutableUnit) -> Result<Self, String> {
        let source_id = executable.primary_source_id()?;
        let (ExecutableEntrypointKind::Function, Some(entry)) =
            executable.entrypoint_identity(None)?
        else {
            return Err("the selected build file must have a primary function".into());
        };
        let revision = &executable.revision().program_revision;
        let primary =
            FunctionBindingOrigin::from_revision(revision, entry).map_err(|e| e.to_string())?;
        let function = executable
            .local_function_for_origin(primary)?
            .ok_or("the selected build file does not own its primary function")?;
        let primary_metadata = executable
            .mir()
            .functions
            .get(&function)
            .ok_or("the selected build file has no primary function metadata")?;
        if primary_metadata.source != source_id
            || primary_metadata.source_role != FunctionSourceRole::Primary
            || primary_metadata.parent.is_some()
            || primary_metadata.kind != FunctionKind::Named
            || exact_source_origin(
                &executable,
                function,
                source_id,
                FunctionSourceRole::Primary,
            )? != primary
        {
            return Err("the selected build file entry is not its primary function".into());
        }

        let compatibility = match revision.compatibility_mode() {
            LanguageCompatibilityMode::RunMat => CompatMode::RunMat,
            LanguageCompatibilityMode::Matlab => CompatMode::Matlab,
            LanguageCompatibilityMode::Strict => CompatMode::Strict,
        };
        let source = &executable.source().text;
        let parser_options = ParserOptions::new(compatibility);
        let (parsed, help) = parse_with_function_help_profile(source, parser_options.into())
            .map_err(|e| format!("cannot read selected build-file declarations: {e}"))?;
        let parsed_functions = parsed
            .body
            .iter()
            .filter_map(|statement| match statement {
                Stmt::Function { name, span, .. } => Some((*span, name.as_str())),
                _ => None,
            })
            .collect::<HashMap<_, _>>();
        require_source_declaration(
            &parsed_functions,
            primary_metadata.span,
            &primary_metadata.name.0,
        )?;
        let help = help
            .into_iter()
            .map(|line| (line.declaration, line.comment))
            .collect::<HashMap<_, _>>();

        let mut local_functions = executable
            .mir()
            .functions
            .iter()
            .filter(|(_, function)| {
                function.source == source_id
                    && function.source_role == FunctionSourceRole::Local
                    && function.parent.is_none()
                    && function.kind == FunctionKind::Named
            })
            .collect::<Vec<_>>();
        if parsed_functions.len() != local_functions.len() + 1 {
            return Err("the selected executable does not contain the full build file".into());
        }
        local_functions.sort_unstable_by_key(|(_, function)| function.span.start);
        let mut locals = HashMap::with_capacity(local_functions.len());
        let mut tasks = Vec::new();
        for (function, metadata) in local_functions {
            let name =
                require_source_declaration(&parsed_functions, metadata.span, &metadata.name.0)?;
            let origin =
                exact_source_origin(&executable, *function, source_id, FunctionSourceRole::Local)?;
            let task_index = if let Some(task_name) = strip_task_suffix(name) {
                let description = help
                    .get(&metadata.span)
                    .map(|span| {
                        source
                            .get(span.start..span.end)
                            .and_then(|comment| comment.strip_prefix('%'))
                            .map(|comment| comment.trim().to_string())
                            .ok_or("selected build task help lies outside its source comment")
                    })
                    .transpose()?;
                let index = tasks.len();
                tasks.push(BuildTaskDeclaration {
                    name: task_name.to_string(),
                    description,
                    origin,
                });
                Some(index)
            } else {
                None
            };
            if locals.insert(origin, task_index).is_some() {
                return Err("the selected build file has duplicate local function identity".into());
            }
        }
        Ok(Self {
            executable,
            primary,
            locals,
            tasks,
            captured: None,
        })
    }

    pub(crate) fn with_captured_path(
        mut self,
        path: PathBuf,
        scope: runmat_filesystem::CapturedReadScope,
        project: BuildProjectAssociation,
    ) -> Self {
        let root = path.parent().map(runmat_filesystem::ordinary_host_path);
        self.captured = Some(Rc::new(BuildFileAccess {
            path,
            root,
            read_scope: scope,
            project,
        }));
        self
    }

    pub(crate) fn read_scope(&self) -> Option<&runmat_filesystem::CapturedReadScope> {
        self.captured.as_ref().map(|captured| &captured.read_scope)
    }

    /// The descriptive host path captured by Core from the selected provider.
    /// It does not grant future I/O. A portable executable or an inline
    /// display name cannot supply a BuildFile path.
    pub fn captured_path(&self) -> Option<&Path> {
        self.captured
            .as_ref()
            .map(|captured| captured.path.as_path())
    }

    /// Descriptor evidence from the original captured filesystem, not the
    /// current directory or the installed RunMat package manifest.
    pub fn project_association(&self) -> Option<&BuildProjectAssociation> {
        self.captured.as_ref().map(|capture| &capture.project)
    }

    pub fn executable(&self) -> &ExecutableUnit {
        &self.executable
    }

    pub fn primary(&self) -> FunctionBindingOrigin {
        self.primary
    }

    /// Task declarations in source order, for the selected file's local list.
    pub fn task_declarations(&self) -> &[BuildTaskDeclaration] {
        &self.tasks
    }

    /// Project one already-admitted local callable's origin. Helpers lacking
    /// the `Task` suffix are not task declarations. No function name is looked
    /// up and this method does not establish that a handle is live.
    pub fn local_task_declaration(
        &self,
        origin: FunctionBindingOrigin,
    ) -> Result<Option<&BuildTaskDeclaration>, &'static str> {
        let index = self
            .locals
            .get(&origin)
            .ok_or("the callable is not a local function of the selected build file")?;
        Ok(index.map(|index| &self.tasks[index]))
    }

    /// Authenticate cell elements against the already selected invocation
    /// and retain the original callable descriptors for later plan ownership.
    pub(crate) fn admit_task_functions(
        &self,
        runtime: &RuntimeContext,
        source: &SelectedProgramSourceOwner,
        registry: &runmat_vm::FunctionRegistry,
        functions: RootedValue,
    ) -> Result<AdmittedBuildTaskFunctions, RuntimeError> {
        self.check_selected(runtime, source)?;
        let Value::Cell(functions_cell) = functions.value() else {
            return Err(task_error("build task functions must be a cell vector"));
        };
        functions_cell.validate_layout().map_err(task_error)?;
        if !matches!(functions_cell.shape.as_slice(), [1, _] | [_, 1] | [0, 0]) {
            return Err(task_error("build task functions must be a cell vector"));
        }

        let mut tasks = Vec::new();
        for value in functions_cell.data() {
            check_task_admission(runtime)?;
            if let Some(task) = self.admit_task_function(runtime, source, registry, value)? {
                tasks.push(task);
            }
        }
        self.check_selected(runtime, source)?;
        Ok(self.admitted_tasks(source, tasks))
    }

    /// An empty authoring value still retains the exact selected source and
    /// captured BuildFile. It can later receive tasks from this invocation.
    pub(crate) fn admit_empty_task_list(
        &self,
        runtime: &RuntimeContext,
        source: &SelectedProgramSourceOwner,
    ) -> Result<AdmittedBuildTaskFunctions, RuntimeError> {
        self.check_selected(runtime, source)?;
        Ok(self.admitted_tasks(source, Vec::new()))
    }

    /// Enumerate the file's declared local tasks without executing its
    /// primary. Issue each callable from the selected registry, then admit
    /// it with the same selector used for supplied localfunctions handles.
    pub(crate) fn admit_declared_task_functions(
        &self,
        runtime: &RuntimeContext,
        source: &SelectedProgramSourceOwner,
        registry: &runmat_vm::FunctionRegistry,
    ) -> Result<AdmittedBuildTaskFunctions, RuntimeError> {
        self.check_selected(runtime, source)?;
        let mut tasks = Vec::with_capacity(self.tasks.len());
        for declaration in &self.tasks {
            check_task_admission(runtime)?;
            let info = registry
                .execution_source_fact_for_origin_in(runtime, declaration.origin)
                .ok_or_else(|| task_error("selected build task has no exact issued source"))?;
            let binding = registry
                .exact_bound_binding(FunctionId(info.function))
                .ok_or_else(|| task_error("selected build task has no live callable binding"))?;
            let value = Value::bound_function_handle(
                info.name,
                binding.function,
                binding.authority,
                info.role,
                info.source_file,
            );
            let task = self
                .admit_task_function(runtime, source, registry, &value)?
                .ok_or_else(|| task_error("selected build task has no authored declaration"))?;
            tasks.push(task);
        }
        self.check_selected(runtime, source)?;
        Ok(self.admitted_tasks(source, tasks))
    }

    fn admitted_tasks(
        &self,
        source: &SelectedProgramSourceOwner,
        tasks: Vec<AdmittedBuildTaskFunction>,
    ) -> AdmittedBuildTaskFunctions {
        AdmittedBuildTaskFunctions {
            tasks,
            source: source.clone(),
            build_file: self.primary,
            captured: self.captured.clone(),
        }
    }

    fn check_selected(
        &self,
        runtime: &RuntimeContext,
        source: &SelectedProgramSourceOwner,
    ) -> Result<(), RuntimeError> {
        check_task_admission(runtime)?;
        require_task_admission_workspace(runtime)?;
        if !source.is_bound_in(runtime)
            || runtime.program_revision() != Some(&self.executable.revision().program_revision)
        {
            return Err(task_error("build file is not selected in this invocation"));
        }
        Ok(())
    }

    fn admit_task_function(
        &self,
        runtime: &RuntimeContext,
        source: &SelectedProgramSourceOwner,
        registry: &runmat_vm::FunctionRegistry,
        value: &Value,
    ) -> Result<Option<AdmittedBuildTaskFunction>, RuntimeError> {
        let Value::BoundFunctionHandle(handle) = value else {
            return Err(task_error(
                "expected a bound local build-file function handle",
            ));
        };
        let BoundFunctionAuthority::Local {
            export: LocalExport::Exact(origin),
            ..
        } = &handle.authority
        else {
            return Err(task_error(
                "build task requires a live local function handle",
            ));
        };
        if handle.source_role != FunctionSourceRole::Local
            || !handle.authority.admits_local(&source.session_lease())
        {
            return Err(task_error(
                "build task handle is not local to the selected session",
            ));
        }
        let declaration = self.local_task_declaration(*origin).map_err(task_error)?;
        let function = FunctionId(handle.function);
        let body = registry
            .get_current(function)
            .ok_or_else(|| task_error("selected build-file definition is absent"))?;
        if body.binding_origin != Some(*origin)
            || body.source_role != FunctionSourceRole::Local
            || handle
                .authority
                .local_definition()
                .is_none_or(|definition| {
                    definition.function() != function.0
                        || !definition.matches(&body.definition_owner)
                })
            || body
                .selected_source_owner
                .as_ref()
                .is_none_or(|owner| !owner.same_issuance(source))
        {
            return Err(task_error(
                "build task handle differs from the selected source definition",
            ));
        }
        // Ignored helpers must be local to this file, but they never supply
        // an action. Resolve the callback graph only for actual tasks.
        let Some(declaration) = declaration else {
            return Ok(None);
        };
        let callback = RootedValue::in_context(value.clone(), runtime)?;
        let (callable, selected) = crate::executable::callback::select_owned(
            &self.executable,
            runtime,
            registry,
            callback.clone(),
        )?;
        if selected != function {
            return Err(task_error("selected task changed its original definition"));
        }
        Ok(Some(AdmittedBuildTaskFunction {
            declaration: declaration.clone(),
            callable,
            callback,
        }))
    }
}

pub(crate) fn require_task_admission_workspace(
    runtime: &RuntimeContext,
) -> Result<(), RuntimeError> {
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "build task admission",
        "retaining selected build declarations and their callable graph requires unrestricted workspace",
    )
}

pub(crate) fn check_task_admission(runtime: &RuntimeContext) -> Result<(), RuntimeError> {
    if runtime.is_cancelled() {
        return Err(runmat_runtime::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(Some(runtime)));
    }
    if let Some(host) = runtime.service_ports().host() {
        host.check_execution()?;
    }
    Ok(())
}

fn task_error(message: impl Into<String>) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:BuildTool:SelectedTaskFunction")
        .build()
}

fn exact_source_origin(
    executable: &ExecutableUnit,
    function: FunctionId,
    source: ProgramSourceId,
    role: FunctionSourceRole,
) -> Result<FunctionBindingOrigin, String> {
    let body = executable
        .functions()
        .get_current(function)
        .ok_or("the selected build-file function has no current compiled body")?;
    let origin = body
        .binding_origin
        .ok_or("the selected build-file function has no immutable origin")?;
    if body
        .source_id
        .and_then(runmat_vm::BytecodeSourceRef::program)
        != Some(source)
        || body.source_role != role
        || executable.local_function_for_origin(origin)? != Some(function)
    {
        return Err("the selected build-file function source or origin does not match".into());
    }
    Ok(origin)
}

fn require_source_declaration<'a>(
    parsed: &HashMap<Span, &'a str>,
    span: Span,
    compiled_name: &str,
) -> Result<&'a str, String> {
    parsed
        .get(&span)
        .copied()
        .filter(|name| *name == function_leaf_name(compiled_name))
        .ok_or_else(|| {
            format!("selected build-file function `{compiled_name}` has no exact declaration")
        })
}

fn strip_task_suffix(name: &str) -> Option<&str> {
    let end = name.len().checked_sub("Task".len())?;
    let (stem, suffix) = name.split_at_checked(end)?;
    suffix.eq_ignore_ascii_case("Task").then_some(stem)
}

/// The tasks a `CleanTask` invocation cleans: `None` (every other task) with
/// no argument, else the tasks its first argument names (a string array,
/// character vector or cell array of character vectors). A task group name
/// selects every task in the group, nested groups included, as in
/// `buildtool clean("mex")`.
fn clean_task_targets(
    plan: &SelectedBuildPlan,
    clean: &str,
    arguments: Option<runmat_runtime::context::RuntimeBuildTaskArgumentGroup<'_>>,
) -> Result<Option<Vec<String>>, RuntimeError> {
    let invalid = |message: String| {
        runmat_runtime::build_runtime_error(message)
            .with_identifier("RunMat:buildplan:InvalidRunInput")
            .build()
    };
    let Some(names) = arguments
        .map(|group| group.clean_task_names(clean))
        .transpose()?
        .flatten()
    else {
        return Ok(None);
    };
    let mut selected = Vec::new();
    for name in names {
        let prefix = format!("{name}:");
        let members = plan
            .tasks()
            .map(|other| other.name())
            .filter(|other| *other == name || other.starts_with(&prefix))
            .filter(|other| *other != clean)
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if members.is_empty() {
            return Err(invalid(format!(
                "task '{clean}': the plan has no task or task group named '{name}'"
            )));
        }
        selected.extend(members);
    }
    Ok(Some(selected))
}

/// Run the action of a built-in task class. The runner calls this only for a
/// task whose authored value has a runtime-registered built-in class; the
/// class selects the action and no callable is involved. `TestTask` needs the
/// caller's test services installed in `runtime`.
pub(crate) async fn run_builtin_task(
    runtime: &RuntimeContext,
    plan: &SelectedBuildPlan,
    task: &str,
    builtin: &runmat_runtime::context::BuiltInBuildTask,
    arguments: Option<runmat_runtime::context::RuntimeBuildTaskArgumentGroup<'_>>,
) -> Result<(), RuntimeError> {
    use runmat_runtime::context::BuiltInBuildTask;
    let failure = |identifier: &str, message: String| {
        runmat_runtime::build_runtime_error(message)
            .with_identifier(identifier)
            .build()
    };
    match builtin {
        BuiltInBuildTask::Clean => {
            let root = plan.root_folder().ok_or_else(|| {
                failure(
                    "RunMat:BuildTool:SelectedTask",
                    "the selected plan has no root folder".to_owned(),
                )
            })?;
            let selected = clean_task_targets(plan, task, arguments)?;
            let others = plan
                .tasks()
                .filter(|other| other.name() != task)
                .filter(|other| {
                    selected
                        .as_ref()
                        .is_none_or(|names| names.iter().any(|name| name == other.name()))
                })
                .map(|other| (other.name(), other.incremental()))
                .collect::<Vec<_>>();
            incremental::clean(root, &others).await;
            Ok(())
        }
        BuiltInBuildTask::CodeIssues(settings) => {
            runmat_runtime::context::run_code_issues_task(runtime, settings).await
        }
        BuiltInBuildTask::Pcode(settings) => {
            let root = plan.root_folder().ok_or_else(|| {
                failure(
                    "RunMat:BuildTool:SelectedTask",
                    "the selected plan has no root folder".to_owned(),
                )
            })?;
            runmat_runtime::context::run_pcode_task(root, settings).await
        }
        BuiltInBuildTask::Mex(settings) => {
            let root = plan.root_folder().ok_or_else(|| {
                failure(
                    "RunMat:BuildTool:SelectedTask",
                    "the selected plan has no root folder".to_owned(),
                )
            })?;
            runmat_runtime::context::run_mex_task(root, settings).await
        }
        BuiltInBuildTask::Test(settings) => {
            let tests = match settings.tests.as_slice() {
                [one] => Value::string(one.as_str()),
                many => runmat_value::StringArray::new(many.to_vec(), vec![1, many.len()])
                    .map(Value::StringArray)
                    .map_err(|error| {
                        failure("RunMat:buildtool:TestTaskFailed", error.to_string())
                    })?,
            };
            let mut arguments = vec![
                tests,
                Value::string("IncludeSubfolders"),
                Value::Bool(settings.include_subfolders),
            ];
            if !settings.tags.is_empty() {
                arguments.push(Value::string("Tag"));
                arguments.push(
                    runmat_value::StringArray::new(
                        settings.tags.clone(),
                        vec![1, settings.tags.len()],
                    )
                    .map(Value::StringArray)
                    .map_err(|error| {
                        failure("RunMat:buildtool:TestTaskFailed", error.to_string())
                    })?,
                );
            }
            for (name, level) in [
                ("OutputDetail", settings.output_detail),
                ("LoggingLevel", settings.logging_level),
            ] {
                if let Some(level) = level {
                    arguments.push(Value::string(name));
                    arguments.push(Value::Num(f64::from(level)));
                }
            }
            if settings.strict {
                arguments.push(Value::string("Strict"));
                arguments.push(Value::Bool(true));
            }
            // The selector object stays rooted until runtests returns.
            let selector = settings
                .selector
                .as_ref()
                .map(|selector| {
                    runmat_runtime::testing::selectors::selector_value(runtime, selector)
                })
                .transpose()?;
            if let Some(selector) = &selector {
                arguments.push(Value::string("Selector"));
                arguments.push(selector.value().clone());
            }
            // Coverage reports measure the SourceFiles only, as MATLAB's
            // TestTask does, including functions the tests call from them.
            if !settings.code_coverage_results.is_empty() {
                arguments.push(Value::string("ReportCoverageFor"));
                arguments.push(
                    runmat_value::StringArray::new(
                        settings.source_files.clone(),
                        vec![1, settings.source_files.len()],
                    )
                    .map(Value::StringArray)
                    .map_err(|error| {
                        failure("RunMat:buildtool:TestTaskFailed", error.to_string())
                    })?,
                );
            }
            let results = runmat_runtime::dispatcher::call_builtin_async_with_outputs_in_context(
                runtime, "runtests", &arguments, 1,
            )
            .await?;
            // Reports are written before the outcome is checked, so a failing
            // run still leaves its test and coverage reports.
            runmat_runtime::context::write_test_task_reports(runtime, settings, results.value())
                .await?;
            let (total, failed) = runmat_runtime::context::failed_test_results(results.value())?;
            if failed > 0 {
                return Err(failure(
                    "RunMat:buildtool:TestTaskFailed",
                    format!("{failed} of {total} tests failed or did not complete"),
                ));
            }
            Ok(())
        }
    }
}
