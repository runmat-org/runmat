//! Source-bound task declarations for a build file selected by a project host.
//!
//! This is the compiler-side input to plan construction. It does not grant
//! session authority to invoke a task or publish a language-level build plan.

use std::collections::HashMap;

use runmat_execution::{
    ExecutableEntrypointKind, FunctionBindingOrigin, LanguageCompatibilityMode,
};
use runmat_parser::{parse_with_function_help, CompatMode, ParserOptions, Stmt};
use runmat_static_analysis::project::composition::function_leaf_name;
use runmat_types::{FunctionId, FunctionKind, FunctionSourceRole, ProgramSourceId, Span};

use crate::ExecutableUnit;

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
pub struct SelectedBuildFile {
    executable: ExecutableUnit,
    primary: FunctionBindingOrigin,
    locals: HashMap<FunctionBindingOrigin, Option<usize>>,
    tasks: Vec<BuildTaskDeclaration>,
}

impl SelectedBuildFile {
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
        let (parsed, help) = parse_with_function_help(source, ParserOptions::new(compatibility))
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
        })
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
