use super::*;
use crate::fusion::FusionPlannerMetadata;
use runmat_parser::ParseProfile;
use runmat_static_analysis::frontend::FrontendProfile;
pub(super) use runmat_static_analysis::project::composition::qualify_companion_classdefs;
use runmat_static_analysis::project::composition::{
    function_leaf_name, function_owner_scope_from_qualified_name, is_class_source_body,
    is_function_source_body, project_symbol_aliases, qualify_companion_functions,
    qualify_private_companion_functions,
};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[path = "compile/companion_queue.rs"]
mod companion_queue;
use companion_queue::CompanionQueue;
#[path = "compile/program_sources.rs"]
pub(super) mod program_sources;
#[path = "compile/test_source_authority.rs"]
mod test_source_authority;
use program_sources::identity::{executable_primary_access_path, executable_source_identity};
use test_source_authority::{CapturedTestSourceAuthority, TestSourceSelection};

enum ExecutableComposition<'a> {
    Default,
    Test(&'a CapturedTestSourceAuthority<'a>),
    Snapshot(
        &'a runmat_package::FrozenProjectHandoff,
        &'a CapturedSourceBytes,
    ),
    #[cfg(not(target_arch = "wasm32"))]
    RetainedPrimary,
}

#[derive(Clone, Copy)]
enum WorkspaceBindings {
    Session,
    Isolated,
}

fn fatal_frontend_diagnostic(
    diagnostics: &[runmat_hir::HirDiagnostic],
) -> Option<&runmat_hir::HirDiagnostic> {
    diagnostics
        .iter()
        .find(|diagnostic| diagnostic.blocks_execution())
}

fn bind_frontend_diagnostic(
    diagnostic: &runmat_hir::HirDiagnostic,
    source_table: &program_sources::ProgramSourceTable,
) -> RunError {
    let mut error = runmat_vm::CompileError::new(diagnostic.message.clone())
        .with_identifier(diagnostic.code.clone())
        .with_span(diagnostic.primary.span);
    if let Some(source) = diagnostic.primary.source {
        error = error.with_source(source);
    }
    bind_compile_error(error, source_table)
}

fn bind_compile_error(
    error: runmat_vm::CompileError,
    source_table: &program_sources::ProgramSourceTable,
) -> RunError {
    let Some(source_id) = error.source else {
        return RunError::Compile(error);
    };
    let Some(source) = source_table
        .source_map
        .entries()
        .iter()
        .find(|entry| entry.source_id == source_id)
    else {
        return RunError::Runtime(
            build_runtime_error("frontend diagnostic refers to an unadmitted program source")
                .with_identifier("RunMat:ExecutableSourceIdentity")
                .build(),
        );
    };
    if source_id == source_table.primary_source() {
        RunError::Compile(error)
    } else {
        RunError::SourceCompile(crate::SourceCompileError {
            error,
            source: source.clone(),
        })
    }
}

mod facts;
use facts::{function_output_arities, mir_local_fact_count_for_entrypoint};

fn source_lookup_cwd(source_name: &str) -> Result<PathBuf, RuntimeError> {
    let source_path = PathBuf::from(source_name);
    if crate::diagnostic_path::source_path_is_absolute(&source_path) {
        return Ok(source_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")));
    }
    runmat_filesystem::current_dir().map_err(|source| {
        build_runtime_error(format!(
            "failed to resolve source working directory: {source}"
        ))
        .with_source(source)
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
    })
}

fn resolved_source_path(source_name: &str, cwd: &Path) -> PathBuf {
    crate::diagnostic_path::resolve_against_base(source_name, cwd)
}

fn path_to_source_name(path: &Path) -> String {
    path.to_string_lossy().to_string()
}

fn package_class_name_from_path(source_path: &Path, root_dir: &Path) -> Option<String> {
    let relative = source_path.strip_prefix(root_dir).ok()?;
    let class_name = source_path.file_stem()?.to_str()?;
    let mut package_segments = Vec::new();
    if let Some(parent) = relative.parent() {
        for component in parent.components() {
            let segment = component.as_os_str().to_str()?;
            if let Some(pkg) = segment.strip_prefix('+') {
                if pkg.is_empty() {
                    return None;
                }
                package_segments.push(pkg.to_string());
            } else if let Some(class) = segment.strip_prefix('@') {
                if class.is_empty() {
                    return None;
                }
                package_segments.push(class.to_string());
            } else {
                return None;
            }
        }
    }
    if package_segments.is_empty() {
        return None;
    }
    package_segments.push(class_name.to_string());
    Some(package_segments.join("."))
}

fn source_index_qualified_function_name(
    source: &runmat_package::FrozenSourceDescriptor,
) -> Option<&str> {
    source.function_qualified_name()
}

fn source_index_qualified_class_name(
    source: &runmat_package::FrozenSourceDescriptor,
) -> Option<&str> {
    source.class_definition_qualified_name()
}

fn is_private_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("private"))
}

fn private_parent_dir_for_source(path: &Path) -> Option<PathBuf> {
    let private_dir = path.parent()?;
    if !is_private_dir(private_dir) {
        return None;
    }
    private_dir.parent().map(Path::to_path_buf)
}

fn source_paths_equivalent(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        if let (Ok(left), Ok(right)) = (std::fs::canonicalize(left), std::fs::canonicalize(right)) {
            if left == right {
                return true;
            }
        }
    }

    #[cfg(windows)]
    {
        windows_source_path_key(left) == windows_source_path_key(right)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
fn windows_source_path_key(path: &Path) -> String {
    let mut text = path.to_string_lossy().replace('/', "\\");
    if let Some(stripped) = text.strip_prefix(r"\\?\UNC\") {
        text = format!(r"\\{stripped}");
    } else if let Some(stripped) = text.strip_prefix(r"\\?\") {
        text = stripped.to_string();
    }
    while text.ends_with('\\') && text.len() > 3 {
        text.pop();
    }
    text.to_ascii_lowercase()
}

fn private_source_visible_to(primary_source_path: &Path, source_path: &Path) -> bool {
    let Some(private_parent) = private_parent_dir_for_source(source_path) else {
        return true;
    };
    primary_source_path
        .parent()
        .is_some_and(|caller_dir| source_paths_equivalent(caller_dir, &private_parent))
}

#[derive(Default)]
pub(super) struct CompanionSourceDiscovery {
    #[cfg(windows)]
    pub canonical_search_root: Option<PathBuf>,
    pub statements: Vec<DiscoveredSourceStatement>,
    pub source_catalog: Option<runmat_package::DiscoveredSourceSymbols>,
    pub project_symbol_aliases: HashMap<String, String>,
    pub private_function_names: HashSet<String>,
    pub private_function_owners: HashMap<String, String>,
    pub private_function_aliases: HashMap<String, HashMap<String, String>>,
    pub observed_sources: Vec<ObservedSourceRevision>,
    parse_failures: HashMap<PathBuf, String>,
    pub project_scripts: HashSet<String>,
}

pub(super) struct ObservedSourceRevision {
    pub access_path: PathBuf,
    pub content_revision: Option<runmat_execution::Digest>,
    pub uses_pcode_reader: bool,
}

pub(super) struct DiscoveredSourceStatement {
    pub statement: runmat_parser::Stmt,
    pub is_private: bool,
    pub is_entry_function: bool,
    pub source: Option<Arc<SourceContextData>>,
}

pub(super) struct ProjectCompilationContext {
    cwd: PathBuf,
    primary_source_path: PathBuf,
    frozen: Option<runmat_package::FrozenProject>,
    selected_frozen_primary: Option<SelectedFrozenPrimary>,
    loose_index: Option<runmat_config::project::ProjectSourceIndex>,
    pub source_catalog: Option<runmat_package::DiscoveredSourceSymbols>,
}

struct SelectedFrozenPrimary {
    requester: runmat_package::ContentDigest,
    digest: runmat_package::ContentDigest,
}

impl ProjectCompilationContext {
    /// Revision of the selected source inventory before companion contents are
    /// read. It invalidates dynamic products when path precedence, package or
    /// class ownership, or the visible private-file set changes.
    pub(super) fn dynamic_inventory_revision(&self) -> runmat_execution::Digest {
        if let Some(revision) = self
            .source_catalog
            .as_ref()
            .and_then(|catalog| catalog.project_revision())
        {
            return runmat_execution::Digest::sha256(revision.cache_namespace());
        }
        let mut files = self
            .loose_index
            .as_ref()
            .map(|index| {
                index
                    .files
                    .iter()
                    .map(|file| {
                        (
                            file.relative_path.to_string_lossy().replace('\\', "/"),
                            file.qualified_name.clone(),
                            file.package_path.clone(),
                            file.class_name.clone(),
                            file.class_qualified_name.clone(),
                            file.is_private,
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        files.sort();
        runmat_execution::Digest::sha256(
            serde_json::to_vec(&files).expect("source inventory rows are serializable"),
        )
    }
}

#[derive(Clone)]
pub(super) struct SourceContextData {
    pub display_name: String,
    pub fullpath_name: Option<String>,
    pub text: String,
}

fn function_names_in_statements(stmts: &[runmat_parser::Stmt]) -> impl Iterator<Item = &str> {
    stmts.iter().filter_map(|stmt| {
        if let runmat_parser::Stmt::Function { name, .. } = stmt {
            Some(name.as_str())
        } else {
            None
        }
    })
}

pub(super) fn source_entry_function(stmts: &[runmat_parser::Stmt]) -> Option<&str> {
    match stmts.first()? {
        runmat_parser::Stmt::Function { name, .. } => Some(name),
        _ => None,
    }
}

fn class_name_in_statements(stmts: &[runmat_parser::Stmt]) -> Option<&str> {
    stmts.iter().find_map(|stmt| {
        if let runmat_parser::Stmt::ClassDef { name, .. } = stmt {
            Some(name.as_str())
        } else {
            None
        }
    })
}

#[cfg(test)]
pub(super) fn source_context_function_names_in_statements(
    stmts: &[runmat_parser::Stmt],
) -> Vec<String> {
    let mut names = Vec::new();
    for stmt in stmts {
        match stmt {
            runmat_parser::Stmt::Function { name, .. } => names.push(name.clone()),
            runmat_parser::Stmt::ClassDef {
                name: class_name,
                members,
                ..
            } => {
                for member in members {
                    if let runmat_parser::ClassMember::Methods { body, .. } = member {
                        for stmt in body {
                            if let runmat_parser::Stmt::Function { name, .. } = stmt {
                                let display_name = if name.contains('.') {
                                    name.clone()
                                } else {
                                    format!("{class_name}.{name}")
                                };
                                names.push(display_name);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    names
}

impl CompanionSourceDiscovery {
    fn extend_body(
        &mut self,
        body: Vec<runmat_parser::Stmt>,
        private_owner_scope: Option<&str>,
        private_aliases: HashMap<String, String>,
        source_context: Option<SourceContextData>,
    ) {
        let source_context = source_context.map(Arc::new);
        let is_private = private_owner_scope.is_some();
        if is_private {
            let owner_scope = private_owner_scope.unwrap_or_default();
            if let Some(function_name) = source_entry_function(&body) {
                self.private_function_names
                    .insert(function_name.to_string());
                self.private_function_owners
                    .insert(function_name.to_string(), owner_scope.to_string());
            }
            if !private_aliases.is_empty() {
                self.private_function_aliases
                    .entry(owner_scope.to_string())
                    .or_default()
                    .extend(private_aliases);
            }
        }
        let function_file = is_function_source_body(&body);
        for (ordinal, stmt) in body.into_iter().enumerate() {
            self.statements.push(DiscoveredSourceStatement {
                statement: stmt,
                is_private,
                is_entry_function: function_file && ordinal == 0,
                source: source_context.clone(),
            });
        }
    }

    pub(super) fn apply_function_precedence(&mut self, primary_function_names: &HashSet<String>) {
        let discovered_private_function_names: HashSet<String> = self
            .statements
            .iter()
            .filter_map(|discovered| {
                if !discovered.is_private || !discovered.is_entry_function {
                    return None;
                }
                if let runmat_parser::Stmt::Function { name, .. } = &discovered.statement {
                    Some(name.clone())
                } else {
                    None
                }
            })
            .collect();

        let old_statements = std::mem::take(&mut self.statements);
        let shadowed_entry = |discovered: &DiscoveredSourceStatement| {
            if let runmat_parser::Stmt::Function { name, .. } = &discovered.statement {
                discovered.is_entry_function
                    && (primary_function_names.contains(name)
                        || (!discovered.is_private
                            && discovered_private_function_names.contains(name)))
            } else {
                false
            }
        };
        let shadowed_sources = old_statements
            .iter()
            .filter(|candidate| shadowed_entry(candidate))
            .filter_map(|candidate| candidate.source.as_ref().map(Arc::as_ptr))
            .collect::<HashSet<_>>();
        self.private_function_names.clear();
        self.private_function_owners.clear();
        self.private_function_aliases.clear();

        for discovered in old_statements {
            if shadowed_entry(&discovered)
                || discovered
                    .source
                    .as_ref()
                    .is_some_and(|source| shadowed_sources.contains(&Arc::as_ptr(source)))
            {
                continue;
            }
            if discovered.is_private && discovered.is_entry_function {
                if let runmat_parser::Stmt::Function { name, .. } = &discovered.statement {
                    self.private_function_names.insert(name.clone());
                    let owner_scope = function_owner_scope_from_qualified_name(name);
                    let owner_scope = if let Some((owner, _)) = name.split_once(".__private__.") {
                        owner.to_string()
                    } else {
                        owner_scope
                    };
                    self.private_function_owners
                        .insert(name.clone(), owner_scope.clone());
                    self.private_function_aliases
                        .entry(owner_scope)
                        .or_default()
                        .insert(function_leaf_name(name).to_string(), name.clone());
                }
            }
            self.statements.push(discovered);
        }
    }
}

fn dependency_composed_name(
    catalog: Option<&runmat_package::DiscoveredSourceSymbols>,
    alias: Option<&runmat_package::PackageAlias>,
    source_id: &runmat_package::StableSourceId,
    original: String,
) -> String {
    let Some(alias) = alias else {
        return original;
    };
    let has_unique_bare_name = catalog.is_some_and(|catalog| {
        catalog.definitions.iter().any(|definition| {
            definition.name == original
                && definition.dependency_alias.as_deref() == Some(alias.as_str())
                && definition.source_id.as_ref() == Some(source_id)
        })
    });
    if has_unique_bare_name {
        original
    } else {
        format!("{alias}.{original}")
    }
}

pub(super) async fn discover_project_compilation_context_async(
    source_name: &str,
) -> Result<Option<ProjectCompilationContext>, RuntimeError> {
    let cwd = source_lookup_cwd(source_name)?;
    let primary_source_path = resolved_source_path(source_name, &cwd);
    let primary_is_local_file =
        runmat_runtime::builtins::common::path_search::path_is_file(&primary_source_path)
            .await
            .map_err(|error| error.into_runtime_error("source resolution"))?;
    if !primary_is_local_file {
        return Ok(None);
    }
    if primary_source_path.parent().is_none() {
        return Ok(None);
    }
    let frozen = runmat_package::discover_frozen_project_from_async(
        &primary_source_path,
        Default::default(),
    )
    .await
    .map_err(|error| {
        build_runtime_error(error.to_string())
            .with_source(error)
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build()
    })?;
    let frozen = if let Some(frozen) = frozen {
        let handoff = runmat_package::FrozenProjectHandoff::new(frozen);
        handoff.validate().map_err(|error| {
            build_runtime_error(error.to_string())
                .with_source(error)
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .build()
        })?;
        Some(handoff.into_project())
    } else {
        None
    };
    let Some(frozen) = frozen else {
        return loose_project_compilation_context(cwd, primary_source_path)
            .await
            .map(Some);
    };
    let source_catalog = Some(runmat_package::source_symbols_from_frozen(
        &frozen,
        &primary_source_path,
    ));
    Ok(Some(ProjectCompilationContext {
        cwd,
        primary_source_path,
        frozen: Some(frozen),
        selected_frozen_primary: None,
        loose_index: None,
        source_catalog,
    }))
}

async fn loose_project_compilation_context(
    cwd: PathBuf,
    primary_source_path: PathBuf,
) -> Result<ProjectCompilationContext, RuntimeError> {
    let parent = primary_source_path
        .parent()
        .ok_or_else(|| build_runtime_error("selected source has no owning directory").build())?;
    let index = runmat_config::project::build_loose_source_index_async(parent)
        .await
        .map_err(|error| {
            build_runtime_error(error.to_string())
                .with_source(error)
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .build()
        })?;
    let catalog =
        runmat_package::source_symbols_from_index(&index, parent, &primary_source_path, None);
    Ok(ProjectCompilationContext {
        cwd,
        primary_source_path,
        frozen: None,
        selected_frozen_primary: None,
        loose_index: Some(index),
        source_catalog: Some(catalog),
    })
}

/// Select only the caller's installed project, or the canonical loose-source
/// scope for a standalone capture. Do not discover a new manifest or test
/// the live existence of the already captured primary file.
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::session) async fn captured_build_file_compilation_context(
    path: &Path,
    source: &crate::ExecutableSource,
    handoff: Option<&runmat_package::FrozenProjectHandoff>,
) -> Result<ProjectCompilationContext, RuntimeError> {
    let directory = path
        .parent()
        .ok_or_else(|| build_runtime_error("selected BuildFile has no owning directory").build())?;
    if let Some(handoff) = handoff {
        handoff.validate().map_err(|error| {
            build_runtime_error(error.to_string())
                .with_source(error)
                .build()
        })?;
        if let Some(primary) = source.captured_primary() {
            primary.validate(handoff, source).map_err(|error| {
                build_runtime_error(error)
                    .with_identifier("RunMat:ExecutableSourceIdentity")
                    .build()
            })?;
            if !path.starts_with(&handoff.project.workspace_root) {
                return Err(build_runtime_error(
                    "selected BuildFile is outside the installed project workspace",
                )
                .with_identifier("RunMat:ExecutableSourceIdentity")
                .build());
            }
        }
        let requester = source
            .owner_identity
            .parse::<runmat_package::ContentDigest>()
            .map_err(|error| {
                build_runtime_error(error.to_string())
                    .with_source(error)
                    .build()
            })?;
        if !handoff.project.graph.packages.contains_key(&requester) {
            return Err(
                build_runtime_error("selected BuildFile has no project package owner").build(),
            );
        }
        let source_catalog = runmat_package::source_symbols_for_selected_requester(
            &handoff.project,
            &requester,
            path,
        );
        Ok(ProjectCompilationContext {
            cwd: directory.to_path_buf(),
            primary_source_path: path.to_path_buf(),
            frozen: Some(handoff.project.clone()),
            selected_frozen_primary: Some(SelectedFrozenPrimary {
                requester,
                digest: runmat_package::ContentDigest::sha256(source.text.as_bytes()),
            }),
            loose_index: None,
            source_catalog: Some(source_catalog),
        })
    } else {
        loose_project_compilation_context(directory.to_path_buf(), path.to_path_buf()).await
    }
}

pub(super) fn project_compilation_context_from_handoff(
    source_name: &str,
    handoff: &runmat_package::FrozenProjectHandoff,
) -> Result<ProjectCompilationContext, RuntimeError> {
    handoff.validate().map_err(|error| {
        build_runtime_error(error.to_string())
            .with_source(error)
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build()
    })?;
    let cwd = source_lookup_cwd(source_name)?;
    let primary_source_path = resolved_source_path(source_name, &cwd);
    let frozen = handoff.project.clone();
    let source_catalog = Some(runmat_package::source_symbols_from_frozen(
        &frozen,
        &primary_source_path,
    ));
    Ok(ProjectCompilationContext {
        cwd,
        primary_source_path,
        frozen: Some(frozen),
        selected_frozen_primary: None,
        loose_index: None,
        source_catalog,
    })
}

/// Exact project source bytes captured with a frozen handoff, keyed by access path.
pub(crate) type CapturedSourceBytes = std::collections::BTreeMap<std::path::PathBuf, Vec<u8>>;

#[derive(Clone, Copy)]
enum FrozenSourceInput<'a> {
    Live { verify_content: bool },
    Captured(&'a CapturedSourceBytes),
}

/// The captured primary is already canonical. Resolve any companion alias
/// through the captured provider, never the process filesystem.
async fn is_captured_primary_alias(companion: &Path, primary: &Path) -> Result<bool, RuntimeError> {
    if companion == primary {
        return Ok(true);
    }
    match runmat_filesystem::canonicalize_async(companion).await {
        Ok(path) => Ok(path == primary),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(build_runtime_error(format!(
            "cannot identify companion {}: {error}",
            companion.display()
        ))
        .with_source(error)
        .build()),
    }
}

async fn compose_frozen_project_async(
    context: &ProjectCompilationContext,
    frozen: &runmat_package::FrozenProject,
    profile: ParseProfile,
    test_authority: Option<&CapturedTestSourceAuthority<'_>>,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    compose_frozen_source_view_async(
        context,
        frozen,
        profile,
        test_authority,
        FrozenSourceInput::Live {
            verify_content: false,
        },
        None,
    )
    .await
}

/// Compose graph-declared companions. Test authorities and captured
/// snapshots supply exact bytes; only an unconstrained view reads providers.
async fn compose_frozen_source_view_async(
    context: &ProjectCompilationContext,
    frozen: &runmat_package::FrozenProject,
    profile: ParseProfile,
    test_authority: Option<&CapturedTestSourceAuthority<'_>>,
    input: FrozenSourceInput<'_>,
    primary_text: Option<&str>,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    let mut out = CompanionSourceDiscovery::default();
    out.source_catalog = context.source_catalog.clone();
    out.project_symbol_aliases = project_symbol_aliases(out.source_catalog.as_ref());
    let visible_sources = match context.selected_frozen_primary.as_ref() {
        Some(selection) => frozen.visible_sources_for_selected_requester(
            &selection.requester,
            &context.primary_source_path,
        ),
        None => frozen.visible_sources(&context.primary_source_path),
    };
    let mut queue = CompanionQueue::new(
        visible_sources
            .iter()
            .map(|item| item.source.qualified_name.as_str()),
        primary_text,
    );
    while let Some(index) = queue.next() {
        let visible = visible_sources[index];
        let source = visible.source;
        let access_path = visible.access_path;
        let verify = matches!(
            input,
            FrozenSourceInput::Live {
                verify_content: true
            }
        );
        let is_primary = if verify {
            is_captured_primary_alias(access_path, &context.primary_source_path).await?
        } else {
            source_paths_equivalent(access_path, &context.primary_source_path)
        };
        if is_primary {
            if context
                .selected_frozen_primary
                .as_ref()
                .is_some_and(|primary| {
                    primary.digest != source.id.content_digest
                        || primary.requester != source.id.package_instance
                })
            {
                return Err(format!(
                    "frozen source aliases the selected BuildFile with a different identity: {}",
                    access_path.display()
                )
                .into());
            }
            continue;
        }
        // `plan = buildfile` in a manifest project reaches the dynamic loader
        // as it does in a loose project (see `is_build_file_source`).
        if is_build_file_source(access_path) {
            continue;
        }
        let test_captured =
            test_authority.and_then(|authority| authority.captured_text_for(access_path));
        let (file_path, contents, uses_pcode_reader) = if let Some(text) = test_captured {
            (access_path.to_path_buf(), Cow::Borrowed(text), false)
        } else if let FrozenSourceInput::Captured(captured) = input {
            let file_path = access_path.to_path_buf();
            let bytes = captured.get(&file_path).ok_or_else(|| {
                format!("captured source is unavailable: {}", file_path.display())
            })?;
            if runmat_package::ContentDigest::sha256(bytes) != source.id.content_digest {
                return Err(format!(
                    "captured source differs from its frozen identity: {}",
                    file_path.display()
                )
                .into());
            }
            if runmat_config::project::is_source_extension(&file_path, "p") {
                let text = runmat_runtime::builtins::io::repl_fs::pcode::decode_pcode_bytes(bytes)
                    .map_err(|error| {
                        format!("invalid P-code source {}: {error}", file_path.display())
                    })?;
                (file_path, Cow::Owned(text), true)
            } else {
                let text = std::str::from_utf8(bytes).map_err(|_| {
                    format!(
                        "captured MATLAB source is not UTF-8: {}",
                        file_path.display()
                    )
                })?;
                (file_path, Cow::Borrowed(text), false)
            }
        } else if verify {
            let bytes = runmat_filesystem::read_async(access_path)
                .await
                .map_err(|error| {
                    build_runtime_error(format!(
                        "failed to read frozen source {}: {error}",
                        access_path.display()
                    ))
                    .with_source(error)
                    .build()
                })?;
            if runmat_package::ContentDigest::sha256(&bytes) != source.id.content_digest {
                return Err(format!(
                    "companion source differs from its frozen identity: {}",
                    access_path.display()
                )
                .into());
            }
            if runmat_config::project::is_source_extension(access_path, "p") {
                let contents =
                    runmat_runtime::builtins::io::repl_fs::pcode::decode_pcode_bytes(&bytes)
                        .map_err(|error| {
                            format!("invalid P-code source {}: {error}", access_path.display())
                        })?;
                (access_path.to_path_buf(), Cow::Owned(contents), true)
            } else {
                let contents = String::from_utf8(bytes).map_err(|_| {
                    format!(
                        "frozen MATLAB source is not UTF-8: {}",
                        access_path.display()
                    )
                })?;
                (access_path.to_path_buf(), Cow::Owned(contents), false)
            }
        } else {
            let file_path =
                runmat_runtime::builtins::io::repl_fs::pcode::prefer_pcode_source_path(access_path)
                    .await
                    .map_err(|error| error.into_runtime_error("source resolution"))?;
            let contents =
                runmat_runtime::builtins::io::repl_fs::pcode::read_source_text_async(&file_path)
                    .await
                    .map_err(|error| {
                        build_runtime_error(format!(
                            "failed to read graph-declared source {}: {error}",
                            file_path.display()
                        ))
                        .with_source(error)
                        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                        .build()
                    })?;
            (file_path, Cow::Owned(contents), true)
        };
        out.observed_sources.push(ObservedSourceRevision {
            access_path: file_path.clone(),
            content_revision: Some(runmat_execution::Digest::sha256(contents.as_bytes())),
            uses_pcode_reader,
        });
        queue.observe(&contents);
        if !contents.contains("classdef") && !contents.contains("function") {
            if primary_text.is_some()
                && visible.directly_visible
                && !source.is_private
                && access_path.parent() == context.primary_source_path.parent()
            {
                out.project_scripts.insert(source.qualified_name.clone());
            }
            continue;
        }
        let mut program =
            runmat_parser::parse_with_profile(&contents, profile).map_err(|error| {
                format!(
                    "failed to parse graph-declared source {}: {error}",
                    file_path.display()
                )
            })?;
        runmat_static_analysis::project::composition::normalize_class_constructor(
            &file_path,
            &mut program.body,
        );
        runmat_static_analysis::project::composition::bind_function_filename(
            &file_path,
            &mut program.body,
        );
        let is_class_source = is_class_source_body(&program.body);
        let is_function_source = is_function_source_body(&program.body);
        if !is_class_source && !is_function_source {
            continue;
        }
        let mut body = program.body;
        let private_owner_scope = source
            .is_private
            .then(|| function_owner_scope_from_qualified_name(&source.qualified_name));
        let primary_visible_private = source.is_private && visible.directly_visible;
        let private_aliases = if let Some(owner_scope) = private_owner_scope.as_deref() {
            qualify_private_companion_functions(&mut body, owner_scope, primary_visible_private)
        } else {
            HashMap::new()
        };
        if is_class_source {
            let qualified = source_index_qualified_class_name(source)
                .map(ToOwned::to_owned)
                .or_else(|| package_class_name_from_path(&file_path, &context.cwd))
                .or_else(|| {
                    visible
                        .dependency_alias
                        .and_then(|_| class_name_in_statements(&body).map(ToOwned::to_owned))
                });
            if let Some(qualified) = qualified {
                let qualified = dependency_composed_name(
                    context.source_catalog.as_ref(),
                    visible.dependency_alias,
                    &source.id,
                    qualified,
                );
                qualify_companion_classdefs(&mut body, &qualified);
            }
        } else if private_owner_scope.is_none() {
            let qualified = source_index_qualified_function_name(source)
                .map(ToOwned::to_owned)
                .or_else(|| package_class_name_from_path(&file_path, &context.cwd))
                .or_else(|| {
                    visible.dependency_alias.and_then(|_| {
                        function_names_in_statements(&body)
                            .next()
                            .map(ToOwned::to_owned)
                    })
                });
            if let Some(qualified) = qualified {
                let qualified = dependency_composed_name(
                    context.source_catalog.as_ref(),
                    visible.dependency_alias,
                    &source.id,
                    qualified,
                );
                qualify_companion_functions(&mut body, &qualified);
            }
        }
        let source_context_path = access_path;
        out.extend_body(
            body,
            private_owner_scope.as_deref(),
            private_aliases,
            Some(SourceContextData {
                display_name: crate::diagnostic_path::display_path_from_base(
                    source_context_path,
                    &context.cwd,
                ),
                fullpath_name: Some(path_to_source_name(source_context_path)),
                text: contents.into_owned(),
            }),
        );
    }
    Ok(out)
}

/// MATLAB function precedence within one folder puts a MEX file before a
/// `.m` file of the same name
/// (https://www.mathworks.com/help/matlab/matlab_prog/function-precedence-order.html).
/// Such a `.m` file is not composed, so calls reach the MEX module through
/// dynamic resolution.
#[cfg(not(target_arch = "wasm32"))]
async fn shadowed_by_sibling_mex(path: &Path) -> Result<bool, RuntimeError> {
    if path.extension().and_then(|ext| ext.to_str()) != Some("m") {
        return Ok(false);
    }
    let Some(suffix) = runmat_mex::mex_suffix() else {
        return Ok(false);
    };
    let module = path.with_extension(suffix);
    runmat_runtime::builtins::common::path_search::path_is_file(&module)
        .await
        .map_err(|error| error.into_runtime_error("source resolution"))
}

#[cfg(target_arch = "wasm32")]
async fn shadowed_by_sibling_mex(_path: &Path) -> Result<bool, RuntimeError> {
    Ok(false)
}

/// A BuildFile authors its Plan only while it is the selected BuildFile
/// (`buildplan(localfunctions)`), so `plan = buildfile` in a script must reach
/// the dynamic loader, which returns the Plan `Plan.load` selects from it.
/// The BuildFile is therefore not composed into the calling program.
#[cfg(not(target_arch = "wasm32"))]
fn is_build_file_source(path: &Path) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some("buildfile.m")
}

#[cfg(target_arch = "wasm32")]
fn is_build_file_source(_path: &Path) -> bool {
    false
}

#[derive(Clone, Copy)]
enum LooseSourceMode {
    Primary,
    PathLookup,
    #[cfg(not(target_arch = "wasm32"))]
    Capture,
}

async fn compose_loose_project_async(
    context: &ProjectCompilationContext,
    source_index: &runmat_config::project::ProjectSourceIndex,
    profile: ParseProfile,
    mode: LooseSourceMode,
    primary_text: Option<&str>,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    let selected_capture = match mode {
        #[cfg(not(target_arch = "wasm32"))]
        LooseSourceMode::Capture => true,
        LooseSourceMode::Primary | LooseSourceMode::PathLookup => false,
    };
    let mut out = CompanionSourceDiscovery {
        source_catalog: context.source_catalog.clone(),
        project_symbol_aliases: project_symbol_aliases(context.source_catalog.as_ref()),
        ..Default::default()
    };
    let Some(parent) = context.primary_source_path.parent() else {
        return Ok(out);
    };
    let mut queue = CompanionQueue::new(
        source_index
            .files
            .iter()
            .map(|item| item.qualified_name.as_str()),
        primary_text,
    );
    let refreshable = !selected_capture && queue.refreshes_path;
    while let Some(index) = queue.next() {
        let source = &source_index.files[index];
        let path = parent.join(&source.source_root).join(&source.relative_path);
        let is_primary = if selected_capture {
            is_captured_primary_alias(&path, &context.primary_source_path).await?
        } else {
            source_paths_equivalent(&path, &context.primary_source_path)
        };
        if is_primary {
            continue;
        }
        if shadowed_by_sibling_mex(&path).await? || is_build_file_source(&path) {
            continue;
        }
        // The index lists name.p in place of a same-folder name.m.
        let uses_pcode_reader = runmat_config::project::is_source_extension(&path, "p");
        let contents = if uses_pcode_reader {
            match runmat_runtime::builtins::io::repl_fs::pcode::read_source_text_async(&path).await
            {
                Ok(text) => Ok(text),
                Err(runmat_runtime::builtins::io::repl_fs::pcode::PcodeSourceReadError::Io(
                    source,
                )) => Err(source),
                // A .p file RunMat cannot decode is not a companion source.
                Err(_) => continue,
            }
        } else {
            runmat_filesystem::read_to_string_async(&path).await
        };
        out.observed_sources.push(ObservedSourceRevision {
            access_path: path.clone(),
            content_revision: contents
                .as_ref()
                .ok()
                .map(|text| runmat_execution::Digest::sha256(text.as_bytes())),
            uses_pcode_reader,
        });
        let contents = match contents {
            Ok(contents) => contents,
            Err(source)
                if matches!(
                    source.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                ) =>
            {
                continue
            }
            Err(source) => {
                return Err(build_runtime_error(format!(
                    "failed to read companion source '{}': {source}",
                    path.display()
                ))
                .with_source(source)
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .build());
            }
        };
        queue.observe(&contents);
        let mut program = match runmat_parser::parse_with_profile(&contents, profile) {
            Ok(program) => program,
            Err(error) => {
                let (line, column) = runmat_static_analysis::project::check_report::source_position(
                    &contents,
                    error.position,
                );
                out.parse_failures
                    .insert(path, format!("{line}:{column}: {error}"));
                continue;
            }
        };
        runmat_static_analysis::project::composition::normalize_class_constructor(
            &path,
            &mut program.body,
        );
        runmat_static_analysis::project::composition::bind_function_filename(
            &path,
            &mut program.body,
        );
        let is_class_source = is_class_source_body(&program.body);
        let is_function_source = is_function_source_body(&program.body);
        if !is_class_source && !is_function_source {
            if path.parent() == Some(parent) && !source.is_private {
                out.project_scripts.insert(source.qualified_name.clone());
            }
            continue;
        }
        // A statically composed sibling cannot observe rehash. Resolve
        // ordinary functions through the session's live source loader in
        // this case. Class, package and private ownership stays lexical.
        if is_function_source
            && !is_class_source
            && !source.is_private
            && path.parent() == Some(parent)
        {
            if refreshable {
                continue;
            }
            // A path-loaded function can have a sibling shadowed by an
            // earlier search root. Leave that call to live resolution.
            if matches!(mode, LooseSourceMode::PathLookup) && !source.qualified_name.contains('.') {
                let selected =
                    runmat_runtime::builtins::common::path_search::find_file_with_extensions(
                        &source.qualified_name,
                        &[".p", ".m"],
                        "function resolution",
                    )
                    .await
                    .map_err(|err| {
                        err.into_identified_runtime_error(
                            "function resolution",
                            "RunMat:FunctionSourceRead",
                        )
                    })?;
                if selected.is_some_and(|other| !source_paths_equivalent(&other, &path)) {
                    continue;
                }
            }
        }
        let mut body = program.body;
        let private_owner_scope = source
            .is_private
            .then(|| function_owner_scope_from_qualified_name(&source.qualified_name));
        let primary_visible_private = private_owner_scope.is_some()
            && if selected_capture {
                private_parent_dir_for_source(&path)
                    .as_deref()
                    .zip(context.primary_source_path.parent())
                    .is_some_and(|(owner, requester)| owner == requester)
            } else {
                private_source_visible_to(&context.primary_source_path, &path)
            };
        let private_aliases = if let Some(owner_scope) = private_owner_scope.as_deref() {
            qualify_private_companion_functions(&mut body, owner_scope, primary_visible_private)
        } else {
            HashMap::new()
        };
        if is_class_source {
            if let Some(qualified) = source.class_definition_qualified_name() {
                qualify_companion_classdefs(&mut body, qualified);
            }
        } else if private_owner_scope.is_none() {
            if let Some(qualified) = source.function_qualified_name() {
                qualify_companion_functions(&mut body, qualified);
            }
        }
        out.extend_body(
            body,
            private_owner_scope.as_deref(),
            private_aliases,
            Some(SourceContextData {
                display_name: crate::diagnostic_path::display_path_from_base(&path, &context.cwd),
                fullpath_name: Some(path_to_source_name(&path)),
                text: contents,
            }),
        );
    }
    Ok(out)
}

pub(super) async fn execution_companions(
    primary_access_path: Option<&str>,
    compat_mode: runmat_parser::CompatMode,
    handoff: Option<&runmat_package::FrozenProjectHandoff>,
    text: &str,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    let context = if let Some(handoff) = handoff {
        let anchor = handoff.project.manifest_path.to_string_lossy();
        project_compilation_context_from_handoff(primary_access_path.unwrap_or(&anchor), handoff)?
    } else if let Some(path) = primary_access_path {
        let Some(context) = discover_project_compilation_context_async(path).await? else {
            return Ok(CompanionSourceDiscovery::default());
        };
        context
    } else {
        return Ok(CompanionSourceDiscovery::default());
    };
    compose_project_compilation_context_async(&context, compat_mode, text).await
}

pub(super) async fn compose_path_function(
    context: &ProjectCompilationContext,
    compat: runmat_parser::CompatMode,
    text: &str,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    if context.frozen.is_none() {
        if let Some(index) = context.loose_index.as_ref() {
            return compose_loose_project_async(
                context,
                index,
                ParserOptions::new(compat).into(),
                LooseSourceMode::PathLookup,
                Some(text),
            )
            .await;
        }
    }
    compose_project_compilation_context_async(context, compat, text).await
}

pub(super) async fn compose_project_compilation_context_async(
    context: &ProjectCompilationContext,
    compat_mode: runmat_parser::CompatMode,
    text: &str,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    let profile = ParserOptions::new(compat_mode).into();
    if let Some(frozen) = context.frozen.as_ref() {
        compose_frozen_source_view_async(
            context,
            frozen,
            profile,
            None,
            FrozenSourceInput::Live {
                verify_content: false,
            },
            Some(text),
        )
        .await
    } else if let Some(index) = context.loose_index.as_ref() {
        compose_loose_project_async(
            context,
            index,
            profile,
            LooseSourceMode::Primary,
            Some(text),
        )
        .await
    } else {
        Ok(CompanionSourceDiscovery::default())
    }
}

async fn compose_project_compilation_context_with_profile(
    context: &ProjectCompilationContext,
    profile: ParseProfile,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    if let Some(frozen) = context.frozen.as_ref() {
        compose_frozen_project_async(context, frozen, profile, None).await
    } else if let Some(loose_index) = context.loose_index.as_ref() {
        compose_loose_project_async(
            context,
            loose_index,
            profile,
            LooseSourceMode::Primary,
            None,
        )
        .await
    } else {
        Ok(CompanionSourceDiscovery::default())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::session) async fn compose_captured_build_file_context(
    context: &ProjectCompilationContext,
    compat_mode: runmat_parser::CompatMode,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    let profile = ParserOptions::new(compat_mode).into();
    match context.frozen.as_ref() {
        Some(frozen) => {
            compose_frozen_source_view_async(
                context,
                frozen,
                profile,
                None,
                FrozenSourceInput::Live {
                    verify_content: true,
                },
                None,
            )
            .await
        }
        None => match context.loose_index.as_ref() {
            Some(index) => {
                compose_loose_project_async(context, index, profile, LooseSourceMode::Capture, None)
                    .await
            }
            None => Ok(CompanionSourceDiscovery::default()),
        },
    }
}

#[cfg(test)]
async fn discover_companion_source_statements_async(
    source_name: &str,
    compat_mode: runmat_parser::CompatMode,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    discover_companions_with_profile(source_name, ParserOptions::new(compat_mode).into()).await
}

async fn discover_companions_with_profile(
    source_name: &str,
    profile: ParseProfile,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    let Some(context) = discover_project_compilation_context_async(source_name).await? else {
        return Ok(CompanionSourceDiscovery::default());
    };
    compose_project_compilation_context_with_profile(&context, profile).await
}

/// A diagnostic name never grants filesystem access. Inline input can use an
/// installed project's manifest as its lookup anchor; only a resolved primary
/// path selects a source file or starts implicit project discovery.
#[cfg(test)]
pub(super) async fn companion_source_statements_for_input_async(
    primary_access_path: Option<&str>,
    compat_mode: runmat_parser::CompatMode,
    handoff: Option<&runmat_package::FrozenProjectHandoff>,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    companion_source_statements_for_input_with_profile(
        primary_access_path,
        ParserOptions::new(compat_mode).into(),
        handoff,
    )
    .await
}

async fn companion_source_statements_for_input_with_profile(
    primary_access_path: Option<&str>,
    profile: ParseProfile,
    handoff: Option<&runmat_package::FrozenProjectHandoff>,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    if let Some(handoff) = handoff {
        let anchor = handoff.project.manifest_path.to_string_lossy();
        companion_source_statements_from_handoff_async(
            primary_access_path.unwrap_or(anchor.as_ref()),
            profile,
            handoff,
            None,
        )
        .await
    } else if let Some(path) = primary_access_path {
        discover_companions_with_profile(path, profile).await
    } else {
        Ok(CompanionSourceDiscovery::default())
    }
}

async fn companion_source_statements_from_handoff_async(
    source_name: &str,
    profile: ParseProfile,
    handoff: &runmat_package::FrozenProjectHandoff,
    test_authority: Option<&CapturedTestSourceAuthority<'_>>,
) -> Result<CompanionSourceDiscovery, RuntimeError> {
    let context = project_compilation_context_from_handoff(source_name, handoff)?;
    compose_frozen_project_async(&context, &handoff.project, profile, test_authority).await
}

impl RunMatSession {
    /// Compile one immutable source/revision product without executing it or
    /// publishing its functions into the interactive session.
    pub async fn compile_executable_unit<'a>(
        &mut self,
        source: impl Into<Cow<'a, crate::ExecutableSource>>,
        program_revision: Option<runmat_execution::ProgramRevision>,
    ) -> std::result::Result<crate::ExecutableUnit, RunError> {
        self.compile_executable_unit_inner(
            source.into(),
            program_revision,
            ExecutableComposition::Default,
        )
        .await
    }

    /// Compile one selected test source from its frozen run, while retaining
    /// the installed project's independent dependency/source authority.
    pub async fn compile_test_executable_unit(
        &mut self,
        source: crate::ExecutableSource,
        descriptor: &runmat_test::descriptor::SourceDescriptor,
        snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        span_only: bool,
    ) -> std::result::Result<crate::ExecutableUnit, RunError> {
        let selection = if span_only {
            TestSourceSelection::Section(descriptor.span)
        } else {
            TestSourceSelection::Whole
        };
        self.compile_test_source_selection(source, descriptor, snapshot, selection)
            .await
    }

    pub(crate) async fn compile_test_class_executable_unit(
        &mut self,
        source: crate::ExecutableSource,
        descriptor: &runmat_test::descriptor::SourceDescriptor,
        snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        class: &runmat_types::ClassIdentity,
    ) -> std::result::Result<crate::ExecutableUnit, RunError> {
        self.compile_test_source_selection(
            source,
            descriptor,
            snapshot,
            TestSourceSelection::Class {
                class,
                span: descriptor.span,
            },
        )
        .await
    }

    async fn compile_test_source_selection(
        &mut self,
        source: crate::ExecutableSource,
        descriptor: &runmat_test::descriptor::SourceDescriptor,
        snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        selection: TestSourceSelection<'_>,
    ) -> std::result::Result<crate::ExecutableUnit, RunError> {
        let authority = CapturedTestSourceAuthority::new(
            snapshot,
            descriptor,
            &source,
            selection,
            self.project_handoff.as_ref(),
        )
        .map_err(|error| {
            RunError::Runtime(
                build_runtime_error(error)
                    .with_identifier("RunMat:ExecutableSourceIdentity")
                    .build(),
            )
        })?;
        self.compile_executable_unit_inner(
            Cow::Owned(source),
            Some(snapshot.program_revision.clone()),
            ExecutableComposition::Test(&authority),
        )
        .await
    }

    /// Evaluate an authenticated fixture declaration without publishing an
    /// interactive binding or sending process-local handles through a codec.
    pub(crate) async fn evaluate_test_fixture_declaration(
        &mut self,
        source: crate::ExecutableSource,
        snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        request: &runmat_test::discovery::MaterializationRequest,
        control: &crate::InvocationControl,
    ) -> std::result::Result<runmat_runtime::execution::RootedValue, RunError> {
        let unit = self
            .compile_test_source_selection(
                source,
                &request.source,
                snapshot,
                TestSourceSelection::SharedFixture(request),
            )
            .await?;
        let invocation = crate::ProcedureInvocation {
            requested_outputs: 1,
            ..crate::ProcedureInvocation::entrypoint()
        };
        self.invoke_executable(&unit, invocation, control)
            .await?
            .try_into_single()
            .map_err(RunError::Runtime)
    }

    /// Compile against an explicit immutable source inventory. Missing captures
    /// are errors, never permission to discover live bytes from a provider.
    pub async fn compile_executable_unit_from_snapshot(
        &mut self,
        source: crate::ExecutableSource,
        program_revision: runmat_execution::ProgramRevision,
        handoff: &runmat_package::FrozenProjectHandoff,
        captured: &CapturedSourceBytes,
    ) -> std::result::Result<crate::ExecutableUnit, RunError> {
        handoff.validate().map_err(|error| {
            RunError::Runtime(
                build_runtime_error(error.to_string())
                    .with_identifier("RunMat:CapturedSourceIdentity")
                    .build(),
            )
        })?;
        let captured_bytes = captured.get(Path::new(source.lookup_path()));
        let descriptor = handoff
            .project
            .all_sources()
            .find(|(_, path)| path.as_path() == Path::new(source.lookup_path()))
            .map(|(descriptor, _)| descriptor);
        let project = handoff.project.revision();
        if !matches!((captured_bytes, descriptor), (Some(bytes), Some(descriptor))
            if bytes.as_slice() == source.text.as_bytes() && runmat_package::ContentDigest::sha256(bytes) == descriptor.id.content_digest)
            || *program_revision.graph_digest()
                != runmat_execution::Digest::from_bytes(*project.graph_digest.bytes())
            || *program_revision.source_digest()
                != runmat_execution::Digest::from_bytes(*project.source_revision.bytes())
        {
            return Err(RunError::Runtime(
                build_runtime_error(
                    "captured executable source does not match its admitted project revision",
                )
                .with_identifier("RunMat:CapturedSourceIdentity")
                .build(),
            ));
        }
        self.compile_executable_unit_inner(
            Cow::Owned(source),
            Some(program_revision),
            ExecutableComposition::Snapshot(handoff, captured),
        )
        .await
    }

    /// The worker has authenticated these source bytes independently. Build
    /// only the admitted file and its own local/nested definitions.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) async fn compile_retained_worker_primary(
        &mut self,
        source: crate::ExecutableSource,
    ) -> std::result::Result<crate::ExecutableUnit, RunError> {
        self.compile_executable_unit_inner(
            Cow::Owned(source),
            None,
            ExecutableComposition::RetainedPrimary,
        )
        .await
    }

    async fn compile_executable_unit_inner(
        &mut self,
        source: Cow<'_, crate::ExecutableSource>,
        program_revision: Option<runmat_execution::ProgramRevision>,
        composition: ExecutableComposition<'_>,
    ) -> std::result::Result<crate::ExecutableUnit, RunError> {
        let frontend = FrontendProfile::default();
        let parse_profile = frontend.parse_profile(ParserOptions::new(self.compat_mode));
        let (test_authority, captured_snapshot, retained_primary) = match composition {
            ExecutableComposition::Default => (None, None, false),
            ExecutableComposition::Test(authority) => (Some(authority), None, false),
            ExecutableComposition::Snapshot(handoff, captured) => {
                (None, Some((handoff, captured)), false)
            }
            #[cfg(not(target_arch = "wasm32"))]
            ExecutableComposition::RetainedPrimary => (None, None, true),
        };
        if retained_primary {
            if self.project_handoff.is_some() || !self.function_registry.functions.is_empty() {
                return Err(RunError::Runtime(
                    build_runtime_error("a retained worker source requires a session without ambient compiler definitions")
                        .with_identifier("RunMat:WorkerTaskHook:CompilerScope")
                        .build(),
                ));
            }
        } else {
            self.ensure_user_path_hydrated().await?;
        }
        let snapshot = captured_snapshot.map(|(handoff, _)| handoff);
        if let (Some(requested), Some(installed)) =
            (program_revision.as_ref(), self.project_revision())
        {
            if *requested.graph_digest()
                != runmat_execution::Digest::from_bytes(*installed.graph_digest.bytes())
            {
                return Err(RunError::Runtime(
                    build_runtime_error(
                        "executable source revision does not match the installed project",
                    )
                    .with_identifier("RunMat:ExecutableRevisionMismatch")
                    .build(),
                ));
            }
        }

        let primary_access_path = if retained_primary {
            Ok(None)
        } else if let Some(authority) = test_authority {
            Ok(authority.primary_access_path().map(str::to_owned))
        } else {
            executable_primary_access_path(&source, snapshot.or(self.project_handoff.as_ref()))
        }
        .map_err(|error| {
            RunError::Runtime(
                build_runtime_error(error)
                    .with_identifier("RunMat:ExecutableSourceIdentity")
                    .build(),
            )
        })?;
        let result = {
            let mut scope = super::source_scope::SourceCompositionScope::enter(self);
            let session = scope.session();
            session.active_source_name = primary_access_path
                .clone()
                .unwrap_or_else(|| source.relative_path.clone());
            session.active_source_fullpath_name = primary_access_path;

            let companion_result = if retained_primary {
                Ok(CompanionSourceDiscovery::default())
            } else if let Some((handoff, captured)) = captured_snapshot {
                let anchor = handoff.project.manifest_path.to_string_lossy();
                match project_compilation_context_from_handoff(
                    session
                        .active_source_fullpath_name
                        .as_deref()
                        .unwrap_or(anchor.as_ref()),
                    handoff,
                ) {
                    Ok(context) => {
                        compose_frozen_source_view_async(
                            &context,
                            &handoff.project,
                            parse_profile,
                            None,
                            FrozenSourceInput::Captured(captured),
                            None,
                        )
                        .await
                    }
                    Err(error) => Err(error),
                }
            } else if let Some(handoff) = session.project_handoff.as_ref() {
                let anchor = handoff.project.manifest_path.to_string_lossy();
                companion_source_statements_from_handoff_async(
                    session
                        .active_source_fullpath_name
                        .as_deref()
                        .unwrap_or(anchor.as_ref()),
                    parse_profile,
                    handoff,
                    test_authority,
                )
                .await
            } else if test_authority.is_some() {
                Ok(CompanionSourceDiscovery::default())
            } else {
                companion_source_statements_for_input_with_profile(
                    session.active_source_fullpath_name.as_deref(),
                    parse_profile,
                    None,
                )
                .await
            };
            let companion_result = companion_result.and_then(|mut companion| {
                if let Some(authority) = test_authority {
                    authority.add_companions(&mut companion, session.compat_mode)?;
                }
                Ok(companion)
            });
            match companion_result {
                Ok(companion) => {
                    session.pending_companion_source_discovery = Some(companion);
                    session.compile_input_with_portable_source(
                        &source.text,
                        Some(&source),
                        test_authority,
                        if retained_primary
                            || test_authority
                                .is_some_and(CapturedTestSourceAuthority::selects_shared_fixture)
                        {
                            WorkspaceBindings::Isolated
                        } else {
                            WorkspaceBindings::Session
                        },
                        frontend,
                    )
                }
                Err(error) => Err(RunError::Runtime(
                    build_runtime_error(format!("project composition failed: {error}"))
                        .with_source(error)
                        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                        .with_identifier("RunMat:ProjectComposition")
                        .build(),
                )),
            }
        };

        let mut prepared = result?;
        let generated_test_default = if let Some(authority) = test_authority {
            let primary = prepared
                .bytecode
                .source_id
                .and_then(runmat_vm::BytecodeSourceRef::program);
            authority
                .check_generated_class_default(&prepared.mir, primary)
                .map_err(|error| {
                    RunError::Runtime(
                        build_runtime_error(error)
                            .with_identifier("RunMat:Testing:SelectedTestCase")
                            .build(),
                    )
                })?
        } else {
            false
        };
        let source_map = prepared
            .portable_source_map
            .take()
            .expect("portable compilation must retain its source table");
        let mut revision = crate::ExecutableRevision::derive_with_selection(
            &source,
            program_revision,
            crate::program_environment(self.compat_mode),
            test_authority.and_then(CapturedTestSourceAuthority::executable_selection),
        );
        if generated_test_default {
            // A selected class execution and its unchanged declaration-only
            // artifact can coexist without a shared callable origin.
            revision.program_revision = runmat_execution::DomainContribution::new(
                "frozen-test-default-constructor-v4",
                runmat_execution::Digest::sha256(revision.source_digest.as_bytes()),
            )
            .and_then(|contribution| {
                revision
                    .program_revision
                    .with_domain_contribution(contribution)
            })
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error.to_string())
                        .with_identifier("RunMat:ExecutableSourceIdentity")
                        .build(),
                )
            })?;
        }
        prepared
            .attach_function_origins(&revision.program_revision, &source_map)
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error.to_string())
                        .with_identifier("RunMat:ExecutableFunctionIdentity")
                        .with_source(error)
                        .build(),
                )
            })?;
        let PreparedExecution {
            mir,
            analysis,
            bytecode,
            published_registry_for_reuse,
            private_companion_function_names,
            mut current_function_ids,
            ..
        } = prepared;
        let mut draft = crate::executable::ExecutableUnitDraft::prepare(
            source.into_owned(),
            revision,
            source_map,
            mir,
            analysis,
            bytecode,
        )
        .map_err(|error| {
            RunError::Runtime(
                build_runtime_error(error)
                    .with_identifier("RunMat:ExecutableProduct")
                    .build(),
            )
        })?;
        let mut excluded_reused_ids = HashSet::new();
        if let Some(remap) = super::semantic_definition::unchanged_product_remap(
            draft.bytecode(),
            &current_function_ids,
            &published_registry_for_reuse,
            &private_companion_function_names,
        ) {
            excluded_reused_ids.extend(remap.values().copied());
            draft
                .rebind_current_definitions(&published_registry_for_reuse, &remap)
                .map_err(|error| {
                    RunError::Runtime(
                        build_runtime_error(error)
                            .with_identifier("RunMat:ExecutableFunctionIdentity")
                            .build(),
                    )
                })?;
            current_function_ids = current_function_ids
                .into_iter()
                .map(|id| remap.get(&id).copied().unwrap_or(id))
                .collect();
        }
        let sealed = draft.seal();
        let unit = self
            .program_service
            .bind_original_dependencies(sealed)
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:ExecutableProduct")
                        .build(),
                )
            })?;
        // The prepared product, not parser membership, decides which bodies
        // this immutable program actually owns after unchanged-body reuse.
        let current = unit.compiled_current_body_ids().map_err(|error| {
            RunError::Runtime(
                build_runtime_error(error)
                    .with_identifier("RunMat:ExecutableProduct")
                    .build(),
            )
        })?;
        if !current.is_disjoint(&excluded_reused_ids) || !current.is_subset(&current_function_ids) {
            return Err(RunError::Runtime(
                build_runtime_error("compiled body selection disagrees with reused definitions")
                    .with_identifier("RunMat:ExecutableProduct")
                    .build(),
            ));
        }
        let selected = super::source_evaluation::selected_static_imports(
            &unit,
            &self.function_registry,
            &current,
            &excluded_reused_ids,
        )
        .map_err(|error| {
            RunError::Runtime(
                build_runtime_error(error)
                    .with_identifier("RunMat:ExecutableStaticImport")
                    .build(),
            )
        })?;
        unit.with_portable_selection(current, selected.imports, selected.targets)
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:ExecutableProduct")
                        .build(),
                )
            })
    }

    #[cfg(test)]
    pub(super) fn executable_source_map(
        &self,
        source: &crate::ExecutableSource,
    ) -> Result<crate::ExecutableSourceMap, String> {
        let entries = self
            .source_pool
            .entries()
            .map(|(source_id, entry)| {
                let display_name = entry.name.to_string();
                let full_path = entry.fullpath_name.as_ref().map(ToString::to_string);
                let (owner_identity, relative_path) = executable_source_identity(
                    source,
                    self.project_handoff.as_ref(),
                    self.current_source_fullpath_name(),
                    &display_name,
                    full_path.as_deref(),
                )?;
                Ok(crate::SourceMapEntry {
                    source_id: runmat_types::ProgramSourceId(
                        u32::try_from(source_id.0)
                            .map_err(|_| "source ordinal exceeds portable identity")?,
                    ),
                    owner_identity,
                    relative_path,
                    content_revision: runmat_execution::Digest::sha256(entry.text.as_bytes()),
                    display_name,
                    full_path,
                    text: entry.text.to_string(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(crate::ExecutableSourceMap::new(entries))
    }

    #[cfg(test)]
    pub(crate) fn published_function_registry_for_testing(&self) -> runmat_vm::FunctionRegistry {
        self.function_registry.clone()
    }

    #[cfg(test)]
    pub(crate) fn compile_input_for_source_name(
        &mut self,
        source_name: &str,
        input: &str,
    ) -> std::result::Result<PreparedExecution, RunError> {
        self.compile_input_with_source_access(source_name, None, input)
    }

    #[cfg(test)]
    pub(crate) fn compile_input_for_source_path(
        &mut self,
        source_path: &str,
        input: &str,
    ) -> std::result::Result<PreparedExecution, RunError> {
        self.compile_input_with_source_access(source_path, Some(source_path), input)
    }

    #[cfg(test)]
    fn compile_input_with_source_access(
        &mut self,
        source_name: &str,
        access_path: Option<&str>,
        input: &str,
    ) -> std::result::Result<PreparedExecution, RunError> {
        let mut scope = super::source_scope::SourceCompositionScope::enter(self);
        let session = scope.session();
        session.active_source_name = source_name.to_string();
        session.active_source_fullpath_name = access_path.map(str::to_owned);
        let handoff = session.project_handoff.clone();
        let companion = futures::executor::block_on(async {
            companion_source_statements_for_input_async(
                access_path,
                session.compat_mode,
                handoff.as_ref(),
            )
            .await
        })
        .map_err(|error| {
            RunError::Runtime(
                build_runtime_error(format!("project composition failed: {error}"))
                    .with_source(error)
                    .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                    .with_identifier("RunMat:ProjectComposition")
                    .build(),
            )
        })?;
        session.pending_companion_source_discovery = Some(companion);
        session.compile_input(input)
    }

    pub(crate) fn compile_input(
        &mut self,
        input: &str,
    ) -> std::result::Result<PreparedExecution, RunError> {
        self.compile_interactive_input(input)
    }

    pub(super) fn compile_interactive_input(
        &mut self,
        input: &str,
    ) -> std::result::Result<PreparedExecution, RunError> {
        self.compile_input_with_portable_source(
            input,
            None,
            None,
            WorkspaceBindings::Session,
            FrontendProfile::default(),
        )
    }

    pub(super) fn canonical_interactive_source(
        &self,
        input: &str,
    ) -> std::result::Result<crate::ExecutableSource, RunError> {
        let display_name = self.current_source_name();
        if let Some(captured) = self.active_primary_source.as_ref() {
            let source = crate::ExecutableSource::with_captured_primary(input, captured.clone())
                .map_err(|error| {
                    RunError::Runtime(
                        build_runtime_error(error)
                            .with_identifier("RunMat:ExecutableSourceIdentity")
                            .build(),
                    )
                })?;
            captured
                .validate(
                    self.project_handoff.as_ref().ok_or_else(|| {
                        RunError::Runtime(
                            build_runtime_error("captured primary has no installed project")
                                .with_identifier("RunMat:ExecutableSourceIdentity")
                                .build(),
                        )
                    })?,
                    &source,
                )
                .map_err(|error| {
                    RunError::Runtime(
                        build_runtime_error(error)
                            .with_identifier("RunMat:ExecutableSourceIdentity")
                            .build(),
                    )
                })?;
            return Ok(source);
        }
        let fallback = crate::ExecutableSource::new("interactive", display_name, input);
        let (owner_identity, relative_path) = executable_source_identity(
            &fallback,
            self.project_handoff.as_ref(),
            self.current_source_fullpath_name(),
            display_name,
            self.current_source_fullpath_name(),
        )
        .map_err(|error| {
            RunError::Runtime(
                build_runtime_error(error)
                    .with_identifier("RunMat:ExecutableSourceIdentity")
                    .build(),
            )
        })?;
        Ok(crate::ExecutableSource::new(
            owner_identity,
            relative_path,
            input,
        ))
    }

    #[tracing::instrument(name = "runtime.compile", skip_all, fields(input_len = input.len()))]
    fn compile_input_with_portable_source(
        &mut self,
        input: &str,
        portable_source: Option<&crate::ExecutableSource>,
        test_authority: Option<&CapturedTestSourceAuthority<'_>>,
        bindings: WorkspaceBindings,
        frontend: FrontendProfile,
    ) -> std::result::Result<PreparedExecution, RunError> {
        let workspace_bindings = match bindings {
            WorkspaceBindings::Session => {
                self.sync_workspace_binding_metadata()
                    .map_err(RunError::Runtime)?;
                self.lowering_workspace_bindings()
            }
            WorkspaceBindings::Isolated => HashMap::new(),
        };
        let source_name = self.current_source_name().to_string();
        let source_fullpath_name = self.current_source_fullpath_name().map(ToString::to_string);
        // Direct text has no admitted file access path. Its display name
        // (even a .m name) does not grant file authority or file-local scope.
        let repl_submission = portable_source.is_none() && source_fullpath_name.is_none();
        // Selected executable sources have already crossed their own authority
        // boundary; resolve an interactive source only for interactive input.
        let interactive_source;
        let source_for_table = match portable_source {
            Some(source) => source,
            None => {
                interactive_source = self.canonical_interactive_source(input)?;
                &interactive_source
            }
        };
        self.source_pool
            .intern_with_fullpath(&source_name, source_fullpath_name.as_deref(), input);
        let (
            ast,
            private_companion_function_names,
            private_companion_function_owners,
            private_companion_function_aliases,
            source_table,
            source_catalog,
            parse_failures,
            project_scripts,
            project_symbol_aliases,
            frozen_initializers,
            folder_methods,
        ) = {
            let _span = info_span!("runtime.parse").entered();
            let profile = frontend.parse_profile(ParserOptions::new(self.compat_mode));
            // At the prompt, a workspace variable keeps `x -1` an expression,
            // as a name assigned in the same submission does.
            let mut ast = if repl_submission {
                runmat_parser::parse_with_profile_and_variables(
                    input,
                    profile,
                    workspace_bindings.keys().map(String::as_str),
                )?
            } else {
                runmat_parser::parse_with_profile(input, profile)?
            };
            if let Some(authority) = test_authority {
                authority
                    .select_program(&mut ast, input, self.compat_mode)
                    .map_err(|error| {
                        RunError::Runtime(
                            build_runtime_error(error)
                                .with_identifier("RunMat:ExecutableSourceIdentity")
                                .build(),
                        )
                    })?;
            } else if repl_submission {
                super::dynamic::lower_interactive_test_case_default_constructor(&mut ast.body)
                    .map_err(RunError::Runtime)?;
            }
            let primary_function_names = if repl_submission {
                function_names_in_statements(&ast.body)
                    .map(str::to_owned)
                    .collect()
            } else {
                source_entry_function(&ast.body)
                    .into_iter()
                    .map(str::to_owned)
                    .collect()
            };
            let mut companion = self
                .pending_companion_source_discovery
                .take()
                .unwrap_or_default();
            companion.apply_function_precedence(&primary_function_names);
            if let Some(authority) = test_authority {
                authority
                    .lower_class_default(&mut ast.body, &mut companion)
                    .map_err(|error| {
                        RunError::Runtime(
                            build_runtime_error(error)
                                .with_identifier("RunMat:Testing:SelectedTestCase")
                                .build(),
                        )
                    })?;
            }
            let mut retained_sources = Vec::new();
            {
                let retained_ids = self
                    .function_registry
                    .functions
                    .values()
                    .filter_map(|function| {
                        function
                            .source_id
                            .and_then(runmat_vm::BytecodeSourceRef::runtime)
                    })
                    .collect::<HashSet<_>>();
                for runtime_id in retained_ids {
                    let source = runtime_id
                        .resolve_in(&self.runtime_context)
                        .and_then(|id| {
                            runmat_runtime::source_context::source_info_in_context(
                                &self.runtime_context,
                                id,
                            )
                        })
                        .ok_or_else(|| {
                            RunError::Runtime(
                            build_runtime_error(
                                "retained function refers to a missing or foreign session source",
                            )
                            .with_identifier("RunMat:ExecutableSourceIdentity")
                            .build(),
                        )
                        })?;
                    let identity =
                        runmat_runtime::source_context::portable_source_identity_in_context(
                            &self.runtime_context,
                            runtime_id,
                        )
                        .ok_or_else(|| {
                            RunError::Runtime(
                                build_runtime_error(
                                    "retained function lacks its original portable source owner",
                                )
                                .with_identifier("RunMat:ExecutableSourceIdentity")
                                .build(),
                            )
                        })?;
                    retained_sources.push((
                        runtime_id,
                        SourceContextData {
                            display_name: source.name.to_string(),
                            fullpath_name: source.fullpath_name.as_deref().map(ToString::to_string),
                            text: source.text.to_string(),
                        },
                        identity,
                    ));
                }
            }
            let source_table = if let Some(authority) = test_authority {
                program_sources::ProgramSourceTable::build_with_test(
                    source_for_table,
                    source_fullpath_name.as_deref(),
                    &companion,
                    ast.body.len(),
                    self.project_handoff.as_ref(),
                    authority,
                    &retained_sources,
                )
            } else {
                program_sources::ProgramSourceTable::build(
                    source_for_table,
                    source_fullpath_name.as_deref(),
                    &companion,
                    ast.body.len(),
                    self.project_handoff.as_ref(),
                    &retained_sources,
                )
            }
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:ExecutableSourceIdentity")
                        .build(),
                )
            })?;
            let frozen_initializers = match test_authority {
                Some(authority) => {
                    authority.compiler_initializers(ast.body.len(), &source_table.statement_sources)
                }
                None => Ok(Vec::new()),
            }
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:Testing:SelectedTestCase")
                        .build(),
                )
            })?;
            let private_companion_function_names =
                std::mem::take(&mut companion.private_function_names);
            let private_companion_function_owners =
                std::mem::take(&mut companion.private_function_owners);
            let private_companion_function_aliases =
                std::mem::take(&mut companion.private_function_aliases);
            let source_catalog = companion.source_catalog.take();
            let project_symbol_aliases = std::mem::take(&mut companion.project_symbol_aliases);
            let folder_methods = runmat_static_analysis::project::composition::class_folder_methods(
                companion
                    .statements
                    .iter()
                    .enumerate()
                    .filter_map(|(i, stmt)| {
                        let path = stmt.source.as_ref()?.fullpath_name.as_deref()?;
                        Some((
                            ast.body.len() + i,
                            std::path::Path::new(path),
                            &stmt.statement,
                            stmt.is_entry_function && !stmt.is_private,
                        ))
                    }),
            );
            if !companion.statements.is_empty() {
                let authored = companion
                    .statements
                    .iter()
                    .filter_map(|discovered| match &discovered.statement {
                        runmat_parser::Stmt::ClassDef { name, .. } => Some(name.clone()),
                        _ => None,
                    })
                    .collect::<HashSet<_>>();
                for discovered in &mut companion.statements {
                    super::dynamic::lower_authored_default_constructor(
                        &mut discovered.statement,
                        &authored,
                    );
                }
                ast.body.extend(
                    companion
                        .statements
                        .drain(..)
                        .map(|discovered| discovered.statement),
                );
            }
            (
                ast,
                private_companion_function_names,
                private_companion_function_owners,
                private_companion_function_aliases,
                source_table,
                source_catalog,
                companion.parse_failures,
                companion.project_scripts,
                project_symbol_aliases,
                frozen_initializers,
                folder_methods,
            )
        };
        let (lowering, mut mir, mut bytecode, analysis) = {
            let _span = info_span!("runtime.lower").entered();
            // WASM registrations are explicit rather than inventory-backed. Install
            // them before analysis so the retained catalog revision is identical to
            // the program environment subsequently bound into the executable.
            runmat_runtime::builtins::wasm_registry::register_all();
            let function_names = self.function_registry.names.clone();
            let function_output_arities = function_output_arities(&self.function_registry);
            let function_modifiers = self.program_service.function_modifiers();
            let known_project_symbols = source_catalog
                .as_ref()
                .map(|catalog| &catalog.symbols)
                .cloned()
                .unwrap_or_default();
            let primary_source = source_table.primary_source();
            let selected_grid_call = if portable_source.is_none() {
                self.runtime_context.selected_grid_layout_bare_call()
            } else {
                None
            };
            let frontend =
                runmat_static_analysis::frontend::analyze_program_with_profile_and_initializers(
                    &ast,
                    &LoweringContext::new(&workspace_bindings)
                        .with_bound_functions(&function_names)
                        .with_function_output_arities(&function_output_arities)
                        .with_function_modifiers(&function_modifiers)
                        .with_known_project_symbols(&known_project_symbols)
                        .with_project_scripts(&project_scripts)
                        .with_project_symbol_aliases(&project_symbol_aliases)
                        .with_top_level_sources(&source_table.statement_sources)
                        .with_class_folder_methods(&folder_methods)
                        .with_primary_source(primary_source)
                        .with_selected_bare_calls(selected_grid_call.as_slice())
                        .with_repl_submission(repl_submission)
                        .with_private_functions(
                            &private_companion_function_owners,
                            &private_companion_function_aliases,
                        )
                        .with_runmat_extensions_enabled(self.compat_mode.allows_runmat_extensions())
                        .with_top_level_await_enabled(self.top_level_await_enabled),
                    source_catalog.as_ref(),
                    frontend,
                    &frozen_initializers,
                );
            if let Some(error) = frontend.lowering_failure {
                return Err(error.into());
            }
            if let Some(error) = frontend.compile_failure {
                return Err(bind_compile_error(error, &source_table));
            }
            if let Some(diagnostic) = fatal_frontend_diagnostic(&frontend.diagnostics) {
                return Err(bind_frontend_diagnostic(diagnostic, &source_table));
            }
            (
                frontend
                    .lowering
                    .expect("canonical frontend returned no lowering without an error"),
                frontend
                    .mir
                    .expect("canonical frontend returned no MIR without an error"),
                frontend
                    .bytecode
                    .expect("canonical frontend returned no bytecode without an error"),
                frontend
                    .facts
                    .expect("canonical frontend returned no analysis without an error"),
            )
        };
        let sources_span = info_span!("runtime.compile.bind_sources").entered();
        if let Some(catalog) = source_catalog
            .as_ref()
            .filter(|_| !self.defer_dependency_errors && !parse_failures.is_empty())
        {
            let paths = source_table
                .source_map
                .entries()
                .iter()
                .map(|entry| entry.full_path.as_deref().map(Path::new))
                .collect::<Vec<_>>();
            if let Some((chain, error)) = runmat_static_analysis::project::reached_parse_failure(
                &lowering,
                &mir,
                source_table.primary_source(),
                &paths,
                catalog,
                &parse_failures,
            ) {
                return Err(RunError::Runtime(
                    build_runtime_error(format!(
                        "Could not parse function source {}:{error}",
                        chain
                            .iter()
                            .map(|path| path.display().to_string())
                            .collect::<Vec<_>>()
                            .join(" -> ")
                    ))
                    .with_identifier("RunMat:FunctionParseError")
                    .build(),
                ));
            }
        }
        crate::ExecutableUnit::retain_vm_layout(&mut bytecode, &lowering.assembly, &mir).map_err(
            |error| {
                RunError::Runtime(
                    build_runtime_error(format!(
                        "failed to retain executable VM layout: {error:?}"
                    ))
                    .with_identifier("RunMat:ExecutableLayout")
                    .build(),
                )
            },
        )?;
        source_table
            .validate_compiled_sources(&bytecode, &lowering.assembly)
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:ExecutableSourceIdentity")
                        .build(),
                )
            })?;
        let private_owners =
            super::private_source_owner::CapturedPrivateSourceOwners::new(&source_table.source_map);
        for function in bytecode.function_registry.functions.values_mut() {
            function.private_source_owner =
                function.source_id.and_then(|id| private_owners.get(id));
        }
        bytecode.bound_functions = bytecode.function_registry.functions.clone();
        let source_projection = source_table
            .intern_runtime_projection(&mut self.source_pool, &self.runtime_context)
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:ExecutableSourceIdentity")
                        .build(),
                )
            })?;
        // Full source/catalog/companion assembly is complete. The following
        // session publication only renames compiler coordinates; retain this
        // analysis's original revision-level function/point identities.
        drop(sources_span);
        let _registry_span = info_span!("runtime.compile.publish_registry").entered();
        let (
            function_registry_after_success,
            next_semantic_function_id_after_success,
            function_id_remap,
            published_registry_for_reuse,
        ) = self.prepare_session_semantic_function_registry(
            &mut bytecode,
            &private_companion_function_names,
            Some(&source_projection),
        )?;
        if !function_id_remap.is_empty() {
            runmat_mir::remap_function_ids(&mut mir, &function_id_remap).map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:ExecutableFunctionIdentity")
                        .build(),
                )
            })?;
            if let Some(layout) = &mut bytecode.layout {
                runmat_vm::remap_layout_function_ids(layout, &function_id_remap).map_err(
                    |error| {
                        RunError::Runtime(
                            build_runtime_error(format!(
                                "failed to publish executable VM layout identities: {error:?}"
                            ))
                            .with_identifier("RunMat:ExecutableFunctionIdentity")
                            .build(),
                        )
                    },
                )?;
            }
        }
        let analysis = analysis
            .rebind_eval_local_functions(&function_id_remap)
            .map_err(|error| {
                RunError::Runtime(
                    build_runtime_error(error)
                        .with_identifier("RunMat:ExecutableFunctionIdentity")
                        .build(),
                )
            })?;
        Ok(PreparedExecution {
            ast,
            lowering,
            mir,
            analysis,
            bytecode,
            portable_source_map: Some(source_table.source_map),
            source_projection,
            function_registry_after_success,
            published_registry_for_reuse,
            private_companion_function_names,
            current_function_ids: function_id_remap.values().copied().collect(),
            next_semantic_function_id_after_success,
        })
    }

    pub(crate) fn populate_callstack(
        &self,
        error: &mut RuntimeError,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) {
        runmat_runtime::execution::preserve_source_call_stack_in_context(error, runtime);
    }

    fn prepare_session_semantic_function_registry(
        &self,
        bytecode: &mut runmat_vm::Bytecode,
        private_companion_function_names: &HashSet<String>,
        source_projection: Option<&program_sources::SourceCompileProjection>,
    ) -> std::result::Result<
        (
            runmat_vm::FunctionRegistry,
            usize,
            HashMap<runmat_hir::FunctionId, runmat_hir::FunctionId>,
            runmat_vm::FunctionRegistry,
        ),
        RunError,
    > {
        let mut session_registry = self.function_registry.clone();
        let mut execution_registry = session_registry.clone();
        if let Some(projection) = source_projection {
            execution_registry
                .project_current_source_ids(|runtime| {
                    projection.program_ref_for_runtime_ref(runtime)
                })
                .map_err(|missing| {
                    RunError::Runtime(
                        build_runtime_error(format!(
                            "retained source {missing:?} is absent from executable provenance"
                        ))
                        .with_identifier("RunMat:ExecutableSourceIdentity")
                        .build(),
                    )
                })?;
        }
        let published_registry_for_reuse = execution_registry.clone();
        // Published semantic functions share the retained executable layout's
        // function-id namespace. Reserve every unit-local layout id before
        // assigning session-stable ids so a closure/local function can never
        // overwrite the entrypoint (or another unremapped unit function).
        let first_id_after_unit = bytecode
            .layout
            .as_ref()
            .and_then(|layout| layout.functions.keys().map(|function| function.0).max())
            .map(|function| {
                function
                    .checked_add(1)
                    .expect("unit-local function identity space exhausted")
            })
            .unwrap_or(0);
        let mut next_semantic_function_id = self.next_semantic_function_id.max(first_id_after_unit);
        let current_registry = bytecode.function_registry();
        if current_registry.functions.is_empty() {
            bytecode.function_registry = execution_registry;
            bytecode.bound_functions = bytecode.function_registry.functions.clone();
            let bindings = semantic_function_bindings(bytecode, &HashSet::new())?;
            runmat_vm::remap_session_entrypoint(bytecode, &HashMap::new(), &bindings).map_err(
                |error| {
                    RunError::Runtime(
                        build_runtime_error(format!("session entrypoint binding: {error}"))
                            .with_identifier("RunMat:SelectedFusionStageProjection")
                            .build(),
                    )
                },
            )?;
            bytecode.function_registry.finalize_selected_image_views();
            session_registry.finalize_selected_image_views();
            return Ok((
                session_registry,
                next_semantic_function_id,
                HashMap::new(),
                published_registry_for_reuse,
            ));
        }

        // Provisional identities remain fresh until the *decorated* product
        // proves same-stage equality immediately before immutable sealing.
        let mut remap = HashMap::new();
        let mut ids: Vec<_> = current_registry.functions.keys().copied().collect();
        ids.sort_by_key(|id| id.0);
        for old_id in ids {
            let new_id = runmat_hir::FunctionId(next_semantic_function_id);
            next_semantic_function_id += 1;
            remap.insert(old_id, new_id);
        }

        let name_remaps: Vec<(String, runmat_hir::FunctionId)> = current_registry
            .names
            .iter()
            .map(|(name, function)| (name.clone(), *function))
            .collect();

        let mut replaced_sources = Vec::new();
        for function in current_registry.functions.values() {
            if !function.publishes_global_name()
                || private_companion_function_names.contains(&function.display_name)
            {
                continue;
            }
            if let Some(existing_id) = session_registry.resolve_name(&function.display_name) {
                if let Some(source_id) = session_registry.get(existing_id).and_then(|existing| {
                    existing
                        .source_id
                        .and_then(runmat_vm::BytecodeSourceRef::runtime)
                }) {
                    if !replaced_sources.contains(&source_id) {
                        replaced_sources.push(source_id);
                    }
                }
            }
        }
        for source_id in replaced_sources {
            // Retire the complete replaced source in both views. The execution
            // view has projected source references, but shares these exact
            // function identities with the durable session view.
            for function in session_registry.functions_for_source(source_id) {
                execution_registry.remove(*function);
            }
            session_registry.remove_source(source_id);
        }

        for (old_id, function) in current_registry.into_functions() {
            let Some(new_id) = remap.get(&old_id).copied() else {
                continue;
            };
            let mut function = function;
            let source = function.source_id.or(bytecode.source_id);
            runmat_vm::remap_session_function(&mut function, new_id, source, &remap).map_err(
                |error| {
                    RunError::Runtime(
                        build_runtime_error(format!("session function remap: {error}"))
                            .with_identifier("RunMat:SelectedFusionStageProjection")
                            .build(),
                    )
                },
            )?;
            let persist_function =
                !private_companion_function_names.contains(&function.display_name);
            execution_registry.insert_replacing_name(function.clone());
            if persist_function {
                if let Some(projection) = source_projection {
                    if let Some(program) = function.source_id {
                        let runtime = projection.runtime_ref_for_program_ref(program).ok_or_else(|| {
                            RunError::Runtime(
                                build_runtime_error("published function source is absent from executable provenance")
                                    .with_identifier("RunMat:ExecutableSourceIdentity")
                                    .build(),
                            )
                        })?;
                        runmat_vm::rebind_session_source(&mut function, Some(runtime)).map_err(
                            |error| {
                                RunError::Runtime(
                                    build_runtime_error(format!(
                                        "session function source rebind: {error}"
                                    ))
                                    .with_identifier("RunMat:SelectedFusionStageProjection")
                                    .build(),
                                )
                            },
                        )?;
                    }
                }
                session_registry.insert_replacing_name(function);
            }
        }
        for (name, old_id) in name_remaps {
            let Some(new_id) = remap.get(&old_id).copied() else {
                continue;
            };
            execution_registry.names.insert(name.clone(), new_id);
            if !private_companion_function_names.contains(&name) {
                session_registry.names.insert(name, new_id);
            }
        }

        bytecode.function_registry = execution_registry;
        bytecode.bound_functions = bytecode.function_registry.functions.clone();
        let bindings = semantic_function_bindings(bytecode, &remap.values().copied().collect())?;
        runmat_vm::remap_session_entrypoint(bytecode, &remap, &bindings).map_err(|error| {
            RunError::Runtime(
                build_runtime_error(format!("session entrypoint remap: {error}"))
                    .with_identifier("RunMat:SelectedFusionStageProjection")
                    .build(),
            )
        })?;
        // Remapping and session publication invalidate the compiler's
        // generation, so seal both published registries before any call.
        bytecode.function_registry.finalize_selected_image_views();
        session_registry.finalize_selected_image_views();
        Ok((
            session_registry,
            next_semantic_function_id,
            remap,
            published_registry_for_reuse,
        ))
    }

    pub(crate) fn normalize_error_namespace(&self, error: &mut RuntimeError) {
        if self.error_namespace != "RunMat" {
            error.identifier =
                runmat_runtime::runtime_error::published_identifier(error, &self.error_namespace);
        }
    }

    /// Compile the input and produce a fusion plan snapshot without executing.
    pub fn compile_fusion_plan(
        &mut self,
        input: &str,
    ) -> std::result::Result<Option<FusionPlanSnapshot>, RunError> {
        let prepared = self.compile_input(input)?;
        let runtime_groups = prepared.bytecode.runtime_fusion_groups();
        let (runtime_graph, runtime_graph_source) = prepared
            .bytecode
            .runtime_accel_graph_for_fusion_with_source(&runtime_groups);
        Ok(build_fusion_snapshot(
            &runtime_groups,
            &prepared
                .bytecode
                .fusion_metadata
                .mir_fusion_candidate_groups,
            &prepared.bytecode.fusion_metadata.instruction_windows,
            Some(FusionPlannerMetadata {
                source: "semantic-mir-analysis".to_string(),
                accel_graph_state: if runtime_graph.is_some() {
                    "present".to_string()
                } else {
                    "missing".to_string()
                },
                accel_graph_source: runtime_graph_source.as_str().to_string(),
                mir_local_fact_count: mir_local_fact_count_for_entrypoint(
                    &prepared.analysis,
                    &prepared.lowering.assembly,
                ),
                mir_diagnostic_count: prepared.analysis.diagnostics.len(),
                mir_fusion_signal_count: prepared.bytecode.fusion_metadata.mir_fusion_signal_count,
                mir_fusion_candidate_group_count: prepared
                    .bytecode
                    .fusion_metadata
                    .mir_fusion_candidate_group_count,
                mir_semantic_instruction_window_count: prepared
                    .bytecode
                    .fusion_metadata
                    .instruction_window_count,
            }),
        ))
    }

    pub(crate) fn prepare_variable_array_for_execution(
        &self,
        bytecode: &runmat_vm::Bytecode,
        updated_var_mapping: &HashMap<String, usize>,
        workspace: &runmat_runtime::workspace::BaseWorkspaceProjectionService,
        runtime: &runmat_runtime::context::RuntimeContext,
        debug_trace: bool,
    ) -> std::result::Result<runmat_vm::InterpreterVars, RuntimeError> {
        let max_var_id = updated_var_mapping.values().copied().max();
        let required_len = max_var_id
            .map(|slot| slot.checked_add(1))
            .unwrap_or(Some(0))
            .ok_or_else(|| {
                build_runtime_error("workspace slot extent overflow")
                    .with_identifier("RunMat:WorkspaceBindingSlots")
                    .build()
            })?
            .max(bytecode.var_count);
        let generation = runmat_runtime::context::RuntimeWorkspaceService::capture_workspace_generation_with_context(
            workspace, runtime,
        )?.ok_or_else(|| {
            build_runtime_error("selected workspace has no canonical read generation")
                .with_identifier("RunMat:Interpreter:WorkspaceGeneration").build()
        })?;
        if debug_trace {
            debug!(
                bytecode_var_count = bytecode.var_count,
                required_len, max_var_id, "[repl] prepare canonical workspace slot leases"
            );
        }
        runmat_vm::InterpreterVars::from_workspace_generation(
            runtime,
            &generation,
            updated_var_mapping
                .iter()
                .map(|(name, slot)| (name.as_str(), *slot)),
            required_len,
        )
    }
}

fn semantic_function_bindings(
    bytecode: &runmat_vm::Bytecode,
    current: &HashSet<runmat_hir::FunctionId>,
) -> Result<Vec<runmat_vm::SessionCallableBinding>, RunError> {
    let registry = &bytecode.function_registry;
    let mut bindings = Vec::new();
    for (pc, instr) in bytecode.instructions.iter().enumerate() {
        if let runmat_vm::Instr::CreateFunctionHandle(name)
        | runmat_vm::Instr::CreateExternalFunctionHandle(name) = instr
        {
            if let Some(function) = registry.resolve_name(name) {
                if matches!(instr, runmat_vm::Instr::CreateFunctionHandle(_)) {
                    bindings.push(runmat_vm::SessionCallableBinding::named(
                        pc,
                        function,
                        name.clone(),
                        session_reference_kind(function, current),
                    ));
                }
                continue;
            }
            if runmat_builtins::builtin_name_is_known(name) {
                continue;
            }
            let constructor =
                registry
                    .resolve_session_constructor_handle(name)
                    .map_err(|message| {
                        RunError::Runtime(
                            build_runtime_error(message)
                                .with_identifier("RunMat:SelectedConstructorHandle")
                                .build(),
                        )
                    })?;
            if let Some(function) = constructor {
                bindings.push(runmat_vm::SessionCallableBinding::constructor(
                    pc,
                    function,
                    name.clone(),
                    session_reference_kind(function, current),
                ));
            }
        }
    }
    Ok(bindings)
}

fn session_reference_kind(
    function: runmat_hir::FunctionId,
    current: &HashSet<runmat_hir::FunctionId>,
) -> runmat_vm::FunctionReferenceKind {
    if current.contains(&function) {
        runmat_vm::FunctionReferenceKind::Local
    } else {
        runmat_vm::FunctionReferenceKind::External
    }
}
#[cfg(test)]
mod source_discovery_tests {
    use super::*;
    use std::fs;

    #[test]
    fn successive_primary_functions_and_nested_companions_keep_source_ownership() {
        let _provider_guard = runmat_filesystem::provider_override_lock();
        let temp = tempfile::TempDir::new().unwrap();
        fs::write(
            temp.path().join("helper.m"),
            "function y = helper(x)\ny = inner(x);\nfunction z = inner(v)\nz = v + 1;\nend\nend\nfunction y = companionPrivate(x)\ny = x + 100;\nend\n",
        )
        .unwrap();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        for name in ["alpha", "beta"] {
            let path = temp.path().join(format!("{name}.m"));
            let text = format!(
                "function y = {name}(x)\narguments\nx double\nend\ny = helper(x);\nend\nfunction y = primaryPrivate(x)\ny = x + 20;\nend\n"
            );
            fs::write(&path, &text).unwrap();
            let unit = futures::executor::block_on(session.compile_executable_unit(
                crate::ExecutableSource::frozen(
                    "source-attribution",
                    path.to_str().unwrap(),
                    path.to_str().unwrap(),
                    text,
                ),
                None,
            ))
            .unwrap();
            unit.primary_function_interface(name).unwrap();
            assert!(
                unit.primary_function_interface("helper").is_err(),
                "companion must not qualify as a primary-file function"
            );
            let primary = unit
                .source_map()
                .entries()
                .iter()
                .find(|entry| entry.relative_path == path.to_str().unwrap())
                .unwrap();
            let helper = unit
                .mir()
                .functions
                .values()
                .find(|metadata| metadata.name.0 == "helper")
                .unwrap();
            assert_ne!(helper.source, primary.source_id);
            let helper_source = unit
                .source_map()
                .entries()
                .iter()
                .find(|entry| entry.source_id == helper.source)
                .unwrap();
            assert!(helper_source.relative_path.ends_with("helper.m"));
            assert!(unit.functions().resolve_name("primaryPrivate").is_none());
            let invoke = |name| crate::ProcedureInvocation {
                requested_outputs: 1,
                ..crate::ProcedureInvocation::function(name, vec![runmat_value::Value::Num(3.0)])
            };
            let control = crate::InvocationControl::default();
            let output = futures::executor::block_on(session.invoke_executable(
                &unit,
                invoke("primaryPrivate"),
                &control,
            ))
            .expect("explicit invocation admits an ordinary primary declaration");
            assert_eq!(output.as_slice(), &[runmat_value::Value::Num(23.0)]);

            let helper_alias = unit.functions().resolve_name("helper").unwrap();
            assert_eq!(unit.named_procedure("helper").unwrap(), Some(helper_alias));
            for (hidden, role) in [
                ("inner", runmat_types::FunctionSourceRole::Nested),
                ("companionPrivate", runmat_types::FunctionSourceRole::Local),
            ] {
                assert!(unit.mir().functions.values().any(|metadata| {
                    metadata.name.0 == hidden
                        && metadata.source == helper.source
                        && metadata.source_role == role
                }));
                let error = futures::executor::block_on(session.invoke_executable(
                    &unit,
                    invoke(hidden),
                    &control,
                ))
                .expect_err("explicit invocation must not admit a foreign or nested helper");
                assert!(matches!(error, RunError::Runtime(ref error)
                    if error.identifier() == Some("RunMat:UndefinedExecutableProcedure")));
            }
            assert!(unit
                .mir()
                .functions
                .values()
                .any(|metadata| metadata.parent.is_some()));
            for (id, metadata) in &unit.mir().functions {
                if let Some(parent) = metadata.parent {
                    assert_eq!(metadata.source, unit.mir().functions[&parent].source);
                }
                if metadata.name.0 == name {
                    assert_eq!(metadata.source, primary.source_id);
                }
                if let Some(function) = unit.bytecode().function_registry.get(*id) {
                    assert_eq!(function.source_id.unwrap().program(), Some(metadata.source));
                }
            }
            for region in &unit.analysis().regions {
                let facts = unit.function_analysis(region.contract.id.function).unwrap();
                let Some(runmat_types::CallableIdentity::BoundFunction(function)) =
                    facts.callable.identity.as_ref()
                else {
                    panic!("region owner self binding");
                };
                assert_eq!(
                    region.contract.source,
                    unit.mir().functions[function].source
                );
            }
        }

        let path = temp.path().join("buildfile.m");
        let text = r#"function plan = buildfile()
plan = buildplan(localfunctions);
plan.DefaultTasks = "observe";
end
function observeTask(~)
% Verify the original caller positions.
assert(nargin == 1);
assert(helper('ignored', 7) == 27);
fid = fopen('ordered-task.txt','w');
assert(fid >= 0);
fprintf(fid,'observe');
fclose(fid);
end
"#;
        fs::write(&path, text).unwrap();
        fs::write(
            temp.path().join("helper.m"),
            "function y = helper(~, x)\ny = x + 10*nargin;\nend",
        )
        .unwrap();
        let source = crate::ExecutableSource::frozen(
            "source-attribution",
            path.to_str().unwrap(),
            path.to_str().unwrap(),
            text,
        );
        let unit = futures::executor::block_on(session.compile_executable_unit(&source, None))
            .expect("compile ignored inputs through the default Core frontend");
        let primary = unit.primary_source_id().unwrap();
        for (name, fixed, named, source_is_primary) in
            [("observeTask", 1, 0, true), ("helper", 2, 1, false)]
        {
            let (&function, body) = unit
                .mir()
                .functions
                .iter()
                .find(|(_, metadata)| metadata.name.0 == name)
                .expect("selected ordered source");
            let layout = unit
                .mir()
                .retained_ordered_function_inputs(function)
                .unwrap()
                .expect("retained ordered declaration");
            assert_eq!(layout.targets().fixed().len(), fixed);
            assert_eq!(layout.targets().bound_positions().count(), named);
            assert_eq!(body.source == primary, source_is_primary);
            let code = unit.functions().get_current(function).unwrap();
            assert_eq!(
                code.binding_origin,
                Some(
                    runmat_execution::FunctionBindingOrigin::from_revision(
                        &unit.revision().program_revision,
                        code.portable_function,
                    )
                    .unwrap()
                ),
            );
        }
        let file = crate::build_tool::SelectedBuildFile::from_executable(unit.clone())
            .expect("retain the authored task and its help text");
        let [task] = file.task_declarations() else {
            panic!("exactly one task in the selected BuildFile");
        };
        assert_eq!(task.name(), "observe");
        assert_eq!(
            task.description(),
            Some("Verify the original caller positions.")
        );
        #[cfg(not(target_arch = "wasm32"))]
        futures::executor::block_on(async {
            let control = crate::InvocationControl::default();
            let selected = session
                .select_build_file_source(Some(&path), &control)
                .await
                .expect("capture the BuildFile in the original session");
            let output = selected.path.with_file_name("ordered-task.txt");
            let file = session
                .compile_selected_build_file_source(selected, &control)
                .await
                .expect("compile the captured BuildFile through the default frontend");
            let plan = session
                .author_selected_build_file(&file, &control)
                .await
                .expect("the original primary must return the authored Plan");
            assert_eq!(plan.default_tasks().collect::<Vec<_>>(), ["observe"]);
            let observe = plan.task("observe").expect("select the authored task");
            assert_eq!(observe.actions().len(), 1);
            assert_eq!(
                observe.description(),
                "Verify the original caller positions."
            );
            assert!(!output.exists(), "authoring must not execute the task");
            session
                .run_selected_build_plan(&file, &plan, &[], &control)
                .await
                .expect("the retained task must accept and discard the actual TaskContext");
            assert_eq!(fs::read_to_string(output).unwrap(), "observe");
        });
    }

    fn discovered_function_names(discovery: &CompanionSourceDiscovery) -> HashSet<String> {
        discovery
            .statements
            .iter()
            .filter_map(|discovered| match &discovered.statement {
                runmat_parser::Stmt::Function { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn precedence_keeps_the_winning_statement_and_its_source_together() {
        let mut discovery = CompanionSourceDiscovery::default();
        let first = "function y = helper(); y = 1; end";
        let private = "function y = helper(); y = 2; end";
        discovery.extend_body(
            runmat_parser::parse(first).unwrap().body,
            None,
            HashMap::new(),
            Some(SourceContextData {
                display_name: "ordinary/helper.m".into(),
                fullpath_name: Some("/project/ordinary/helper.m".into()),
                text: first.into(),
            }),
        );
        discovery.extend_body(
            runmat_parser::parse(private).unwrap().body,
            Some("owner"),
            HashMap::new(),
            Some(SourceContextData {
                display_name: "private/helper.m".into(),
                fullpath_name: Some("/project/private/helper.m".into()),
                text: private.into(),
            }),
        );
        discovery.apply_function_precedence(&HashSet::new());
        assert_eq!(discovery.statements.len(), 1);
        assert!(discovery.statements[0].is_private);
        assert_eq!(
            discovery.statements[0]
                .source
                .as_ref()
                .unwrap()
                .display_name,
            "private/helper.m"
        );
    }

    #[test]
    fn loose_runtime_companions_use_the_shared_matlab_source_index() {
        let _provider_guard = runmat_filesystem::provider_override_lock();
        let temp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(temp.path().join("+pkg")).unwrap();
        fs::create_dir_all(temp.path().join("private")).unwrap();
        fs::create_dir_all(temp.path().join("ordinary-nested")).unwrap();
        let main = temp.path().join("main.m");
        fs::write(&main, "value = helper(1);").unwrap();
        fs::write(
            temp.path().join("helper.m"),
            "function y = helper(x)\ny = x;\nend",
        )
        .unwrap();
        fs::write(
            temp.path().join("alternate.m"),
            "function y = helper(x)\ny = x+1;\nend",
        )
        .unwrap();
        fs::write(
            temp.path().join("+pkg/tool.m"),
            "function y = tool(x)\ny = x;\nend",
        )
        .unwrap();
        fs::write(
            temp.path().join("private/secret.m"),
            "function y = secret(x)\ny = x;\nend",
        )
        .unwrap();
        fs::write(
            temp.path().join("ordinary-nested/hidden.m"),
            "function y = hidden(x)\ny = x;\nend",
        )
        .unwrap();

        let discovery = futures::executor::block_on(discover_companion_source_statements_async(
            main.to_str().unwrap(),
            runmat_parser::CompatMode::RunMat,
        ))
        .expect("discover loose companion sources");
        let names = discovered_function_names(&discovery);
        assert!(names.contains("helper"));
        assert!(names.contains("alternate"));
        assert!(names.contains("pkg.tool"));
        assert!(names.contains("secret"));
        assert!(!names.iter().any(|name| name.ends_with("hidden")));

        let selected = futures::executor::block_on(execution_companions(
            main.to_str(),
            runmat_parser::CompatMode::RunMat,
            None,
            "value = helper(1);",
        ))
        .expect("prepare selected loose companions");
        assert_eq!(
            discovered_function_names(&selected),
            HashSet::from(["helper".to_string()])
        );
        for (text, eager) in [
            ("rehash path; value = helper(1);", false),
            ("note = 'rehash'; value = helper(1);", true),
        ] {
            let plan = futures::executor::block_on(execution_companions(
                main.to_str(),
                runmat_parser::CompatMode::RunMat,
                None,
                text,
            ))
            .expect("resolve refreshed source");
            assert_eq!(discovered_function_names(&plan).contains("helper"), eager);
        }
        assert_eq!(selected.observed_sources.len(), 1);
        assert!(selected
            .source_catalog
            .unwrap()
            .symbols
            .contains("pkg.tool"));
    }

    #[test]
    fn inline_project_lookup_uses_manifest_authority_and_root_private_visibility() {
        let _provider_guard = runmat_filesystem::provider_override_lock();
        let temp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(temp.path().join("private")).unwrap();
        fs::create_dir_all(temp.path().join("nested/private")).unwrap();
        fs::write(
            temp.path().join("runmat.toml"),
            "[package]\nname = \"inline-project\"\n[sources]\nroots = [\".\"]\n",
        )
        .unwrap();
        let main = temp.path().join("main.m");
        fs::write(&main, "value = helper();").unwrap();
        fs::write(
            temp.path().join("helper.m"),
            "function y = helper(); y = 1; end",
        )
        .unwrap();
        fs::write(
            temp.path().join("private/root_secret.m"),
            "function y = root_secret(); y = 2; end",
        )
        .unwrap();
        fs::write(
            temp.path().join("nested/private/nested_secret.m"),
            "function y = nested_secret(); y = 3; end",
        )
        .unwrap();
        let project = futures::executor::block_on(
            runmat_package::discover_frozen_project_from_async(&main, Default::default()),
        )
        .unwrap()
        .unwrap();
        let handoff = runmat_package::FrozenProjectHandoff::new(project);
        let discovery = futures::executor::block_on(companion_source_statements_for_input_async(
            None,
            runmat_parser::CompatMode::RunMat,
            Some(&handoff),
        ))
        .unwrap();
        let names = discovered_function_names(&discovery);
        assert!(names.contains("helper"));
        assert!(names.contains("root_secret"));
        assert!(!names.contains("nested_secret"));
        let symbols = &discovery.source_catalog.as_ref().unwrap().symbols;
        assert!(symbols.contains("root_secret"));
        assert!(!symbols.contains("nested_secret"));
        let inline = futures::executor::block_on(companion_source_statements_for_input_async(
            None,
            runmat_parser::CompatMode::RunMat,
            None,
        ))
        .unwrap();
        assert!(inline.statements.is_empty());
        assert!(inline.source_catalog.is_none());
    }

    #[test]
    fn frozen_runtime_companions_enforce_alias_transitive_and_private_visibility() {
        let _provider_guard = runmat_filesystem::provider_override_lock();
        let temp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(temp.path().join("src")).unwrap();
        fs::write(
            temp.path().join("runmat.toml"),
            r#"
[package]
name = "root"

[sources]
roots = ["src"]

[dependencies]
middle = { path = "deps/middle" }
"#,
        )
        .unwrap();
        let main = temp.path().join("src/main.m");
        fs::write(&main, "value = middle.api();").unwrap();
        fs::create_dir_all(temp.path().join("deps/middle/src/private")).unwrap();
        fs::write(
            temp.path().join("deps/middle/runmat.toml"),
            r#"
[package]
name = "middle"

[sources]
roots = ["src"]

[dependencies]
leaf = { path = "deps/leaf" }
"#,
        )
        .unwrap();
        fs::write(
            temp.path().join("deps/middle/src/api.m"),
            "function y = api(); y = 1; end",
        )
        .unwrap();
        fs::write(
            temp.path().join("deps/middle/src/private/secret.m"),
            "function y = secret(); y = 2; end",
        )
        .unwrap();
        fs::create_dir_all(temp.path().join("deps/middle/deps/leaf/src")).unwrap();
        fs::write(
            temp.path().join("deps/middle/deps/leaf/runmat.toml"),
            r#"
[package]
name = "leaf"

[sources]
roots = ["src"]
"#,
        )
        .unwrap();
        fs::write(
            temp.path().join("deps/middle/deps/leaf/src/transitive.m"),
            "function y = transitive(); y = 3; end",
        )
        .unwrap();

        let discovery = futures::executor::block_on(discover_companion_source_statements_async(
            main.to_str().unwrap(),
            runmat_parser::CompatMode::RunMat,
        ))
        .expect("discover frozen companion sources");
        let names = discovered_function_names(&discovery);
        assert!(names.contains("api"));
        assert!(!names.iter().any(|name| name.ends_with("secret")));
        assert!(!names.iter().any(|name| name.ends_with("transitive")));
        assert_eq!(
            discovery.project_symbol_aliases.get("middle.api"),
            Some(&"api".to_string())
        );
    }
}

#[cfg(test)]
#[path = "compile/name_binding_tests.rs"]
mod name_binding_tests;
#[cfg(test)]
#[path = "compile/portable_source_tests.rs"]
mod portable_source_tests;
#[cfg(test)]
#[path = "compile/stage_remap_tests.rs"]
mod stage_remap_tests;
