use super::super::super::compile as session_compile;
use super::super::super::*;
use runmat_runtime::builtins::common::path_search::FileCandidateOrigin;
use std::path::Path;
use std::rc::Rc;

pub(super) struct DynamicCompileRequest<'a> {
    #[cfg(not(target_arch = "wasm32"))]
    pub evaluator: &'a super::super::super::source_evaluation::SessionSourceEvaluator,
    pub name: &'a str,
    pub path: &'a Path,
    pub path_origin: &'a runmat_runtime::builtins::common::path_search::FileCandidateOrigin,
    pub source_text: &'a str,
    pub project_context: Option<&'a super::super::super::compile::ProjectCompilationContext>,
    pub compat: CompatMode,
    pub staged_plugin: bool,
    pub top_level_await_enabled: bool,
    pub project_handoff: Option<&'a runmat_package::FrozenProjectHandoff>,
    pub phase: &'a runmat_runtime::user_functions::DynamicFunctionLoadPhase,
    /// A dependency is admitted for its class declaration, never invoked.
    pub dependency_only: bool,
}

pub(super) struct CompiledDynamicProduct {
    pub unit: crate::ExecutableUnit,
    pub unit_bytes: Arc<[u8]>,
    pub admitted: Rc<runmat_vm::AdmittedExecutableUnit>,
    pub source_records: Arc<[runmat_runtime::source_context::ProgramSourceRecord]>,
    pub selection: super::super::super::DynamicDependencyIdentity,
    pub dependencies: Arc<[super::super::super::DynamicFunctionDependency]>,
    pub has_implicit_constructor: bool,
}

pub(in crate::session) async fn compile_debugger_source(
    runtime: &runmat_runtime::context::RuntimeContext,
    name: &str,
    compat: CompatMode,
    top_level_await_enabled: bool,
    project_handoff: Option<&runmat_package::FrozenProjectHandoff>,
) -> Result<crate::ExecutableUnit, RuntimeError> {
    let source =
        runmat_runtime::builtins::io::repl_fs::run::resolve_debuggable_source(runtime, name)
            .await?;
    let path_name = source.path.to_string_lossy();
    let project_context = if let Some(handoff) = project_handoff {
        Some(session_compile::project_compilation_context_from_handoff(
            &path_name, handoff,
        ))
        .transpose()
    } else {
        session_compile::discover_project_compilation_context_async(&path_name).await
    }
    .map_err(|error| {
        build_runtime_error(error.to_string())
            .with_identifier("RunMat:dbstop:SourceComposition")
            .with_source(error)
            .build()
    })?;
    Ok(compile_dynamic_source(DynamicSourceRequest {
        path: &source.path,
        source: DynamicSourceInput::Lookup {
            origin: &source.origin,
            text: &source.text,
        },
        project_context: project_context.as_ref(),
        compat,
        staged_plugin: false,
        top_level_await_enabled,
        project_handoff,
        callable: None,
    })
    .await?
    .unit)
}

/// Feed the original captured bytes into the dynamic frontend without
/// discovering another project, reopening the primary, or borrowing a session.
#[cfg(not(target_arch = "wasm32"))]
pub(in crate::session) async fn compile_build_tool_source(
    path: &Path,
    text: String,
    environment: &super::DynamicFunctionEnvironment,
) -> Result<crate::ExecutableUnit, RuntimeError> {
    let handoff = environment.project_handoff.as_ref();
    let source = crate::ExecutableSource::from_selected_path_text(
        path,
        text,
        handoff.map(|handoff| &handoff.project),
    )
    .await
    .map_err(source_identity_error)?;
    let context =
        session_compile::captured_build_file_compilation_context(path, &source, handoff).await?;
    Ok(compile_dynamic_source(DynamicSourceRequest {
        path,
        source: DynamicSourceInput::CapturedBuildFile(source),
        project_context: Some(&context),
        compat: environment.compat,
        staged_plugin: false,
        top_level_await_enabled: environment.top_level_await_enabled,
        project_handoff: handoff,
        callable: None,
    })
    .await?
    .unit)
}

pub(super) async fn compile_dynamic_product(
    request: DynamicCompileRequest<'_>,
) -> Result<CompiledDynamicProduct, RuntimeError> {
    let DynamicCompileRequest {
        #[cfg(not(target_arch = "wasm32"))]
        evaluator,
        name,
        path,
        path_origin,
        source_text,
        project_context,
        compat,
        staged_plugin,
        top_level_await_enabled,
        project_handoff,
        phase,
        dependency_only,
    } = request;
    let CompiledSource {
        unit,
        primary_source,
        dependencies,
        implicit_constructor,
    } = compile_dynamic_source(DynamicSourceRequest {
        path,
        source: DynamicSourceInput::Lookup {
            origin: path_origin,
            text: source_text,
        },
        project_context,
        compat,
        staged_plugin,
        top_level_await_enabled,
        project_handoff,
        callable: Some((name, phase, dependency_only)),
    })
    .await?;
    seal_dynamic_product(
        #[cfg(not(target_arch = "wasm32"))]
        evaluator,
        unit,
        primary_source,
        dependencies,
        name,
        phase,
        dependency_only,
        implicit_constructor,
        staged_plugin,
    )
}

struct DynamicSourceRequest<'a> {
    path: &'a Path,
    source: DynamicSourceInput<'a>,
    project_context: Option<&'a super::super::super::compile::ProjectCompilationContext>,
    compat: CompatMode,
    staged_plugin: bool,
    top_level_await_enabled: bool,
    project_handoff: Option<&'a runmat_package::FrozenProjectHandoff>,
    callable: Option<(
        &'a str,
        &'a runmat_runtime::user_functions::DynamicFunctionLoadPhase,
        bool,
    )>,
}

#[allow(clippy::large_enum_variant)]
enum DynamicSourceInput<'a> {
    Lookup {
        origin: &'a FileCandidateOrigin,
        text: &'a str,
    },
    #[cfg(not(target_arch = "wasm32"))]
    CapturedBuildFile(crate::ExecutableSource),
}

struct CompiledSource {
    unit: crate::ExecutableUnit,
    primary_source: runmat_types::ProgramSourceId,
    dependencies: Arc<[super::super::super::DynamicFunctionDependency]>,
    implicit_constructor: Option<runmat_types::ClassIdentity>,
}

// Both source inspection and callable admission need the authored compiler
// product. Only a callable needs an entrypoint and a sealed transport bundle.
async fn compile_dynamic_source(
    request: DynamicSourceRequest<'_>,
) -> Result<CompiledSource, RuntimeError> {
    let DynamicSourceRequest {
        path,
        source,
        project_context,
        compat,
        staged_plugin,
        top_level_await_enabled,
        project_handoff,
        callable,
    } = request;
    let path_name = path.to_string_lossy();
    let source_text = match &source {
        DynamicSourceInput::Lookup { text, .. } => *text,
        #[cfg(not(target_arch = "wasm32"))]
        DynamicSourceInput::CapturedBuildFile(source) => &source.text,
    };
    let source_catalog = project_context.and_then(|context| context.source_catalog.clone());
    let parser = super::super::parallel_plugin_source::parser_profile(compat);
    let mut ast = parse_with_options(source_text, parser).map_err(|error| {
        let (line, column) = runmat_static_analysis::project::check_report::source_position(
            source_text,
            error.position,
        );
        build_runtime_error(format!(
            "Could not parse function source '{}':{line}:{column}: {error}",
            path.display()
        ))
        .with_identifier("RunMat:FunctionParseError")
        .build()
    })?;
    if let Some((name, phase, _)) = callable {
        if path.file_stem().and_then(|stem| stem.to_str()) == Some(name) {
            runmat_static_analysis::project::composition::bind_function_filename(
                path,
                &mut ast.body,
            );
        }
        if staged_plugin {
            super::super::parallel_plugin_source::check_authored_class(&ast.body, name)?;
            super::super::constructor::qualify_handle_source_classdef(name, &mut ast.body)?;
            super::super::constructor::qualify_requested_source_classdef(phase, &mut ast.body)?;
        } else if matches!(
            phase,
            runmat_runtime::user_functions::DynamicFunctionLoadPhase::Handle { class: None, .. }
        ) {
            super::super::constructor::qualify_handle_source_classdef(name, &mut ast.body)?;
        } else {
            super::super::constructor::qualify_requested_source_classdef(phase, &mut ast.body)?;
            super::super::constructor::qualify_package_class_source(name, phase, &mut ast.body);
        }
    }
    use runmat_runtime::user_functions::DynamicFunctionLoadPhase as Phase;
    let implicit_constructor = match callable {
        Some((
            name,
            Phase::AfterSemantic | Phase::Handle { .. } | Phase::RegisteredConstructorSource(_),
            false,
        )) => {
            super::super::constructor::lower_selected_root_default_constructor(name, &mut ast.body)?
        }
        _ => None,
    };
    let mut companion = match (&source, project_context) {
        #[cfg(not(target_arch = "wasm32"))]
        (DynamicSourceInput::CapturedBuildFile(_), Some(context)) => {
            session_compile::compose_captured_build_file_context(context, compat).await
        }
        (
            DynamicSourceInput::Lookup {
                origin: FileCandidateOrigin::SearchRoot { .. },
                ..
            },
            Some(context),
        ) => session_compile::compose_path_function(context, compat, source_text).await,
        (_, Some(context)) => {
            session_compile::compose_project_compilation_context_async(context, compat, source_text)
                .await
        }
        (_, None) => Ok(session_compile::CompanionSourceDiscovery::default()),
    }
    .map_err(|error| {
        build_runtime_error(format!(
            "Could not compose function source '{}': {error}",
            path.display()
        ))
        .with_identifier("RunMat:FunctionCompositionError")
        .with_source(error)
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
    })?;
    let primary_function_names = session_compile::source_entry_function(&ast.body)
        .into_iter()
        .map(str::to_owned)
        .collect::<HashSet<_>>();
    companion.apply_function_precedence(&primary_function_names);
    let (executable_source, path_origin) = match source {
        DynamicSourceInput::Lookup { origin, text } => (
            session_compile::program_sources::ProgramSourceTable::dynamic_root(
                path_name.as_ref(),
                text,
                project_handoff,
                origin,
            )
            .map_err(source_identity_error)?,
            Some(origin),
        ),
        #[cfg(not(target_arch = "wasm32"))]
        DynamicSourceInput::CapturedBuildFile(source) => (source, None),
    };
    #[cfg(windows)]
    if let Some(path_origin) = path_origin {
        companion.canonical_search_root =
            canonical_companion_search_root(path_origin, &companion).await?;
    }
    let primary_statement_count = ast.body.len();
    use session_compile::program_sources::ProgramSourceTable;
    let source_table = match path_origin {
        Some(path_origin) => ProgramSourceTable::build_dynamic(
            &executable_source,
            path_name.as_ref(),
            &companion,
            primary_statement_count,
            project_handoff,
            path_origin,
        ),
        None => ProgramSourceTable::build(
            &executable_source,
            Some(path_name.as_ref()),
            &companion,
            primary_statement_count,
            project_handoff,
            &[],
        ),
    }
    .map_err(source_identity_error)?;
    if !companion.statements.is_empty() {
        // A companion class file that declares no constructor gets the
        // language's default constructor here, at the producer, exactly as
        // the session compiler gives one to its companion classes: its
        // instances then carry selected class facts, so builtins can call
        // their methods.
        let authored = ast
            .body
            .iter()
            .chain(companion.statements.iter().map(|entry| &entry.statement))
            .filter_map(|statement| match statement {
                runmat_parser::Stmt::ClassDef { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect::<HashSet<_>>();
        for entry in &mut companion.statements {
            super::super::lower_authored_default_constructor(&mut entry.statement, &authored);
        }
        ast.body
            .extend(companion.statements.drain(..).map(|entry| entry.statement));
    }
    let mut revision = super::super::dynamic_executable_revision(
        &executable_source,
        &source_table.source_map,
        compat,
    )?;
    if staged_plugin {
        // The exact selected frontend differs from the ordinary dynamic
        // compiler even when a later cache observes the same source bytes.
        let contribution = runmat_execution::DomainContribution::new(
            "selected-native-test-plugin-source-v1",
            runmat_execution::Digest::sha256(executable_source.text.as_bytes()),
        )
        .map_err(|error| source_identity_error(error.to_string()))?;
        revision.program_revision = revision
            .program_revision
            .with_domain_contribution(contribution)
            .map_err(|error| source_identity_error(error.to_string()))?;
    }
    if let Some(class) = &implicit_constructor {
        // The original source content stays identical to a declaration-only
        // dependency's. Separate their executable origins at the producer.
        let contribution = runmat_execution::DomainContribution::new(
            "dynamic-root-default-constructor-v1",
            runmat_execution::Digest::sha256(class.display_name()),
        )
        .map_err(|error| source_identity_error(error.to_string()))?;
        revision.program_revision = revision
            .program_revision
            .with_domain_contribution(contribution)
            .map_err(|error| source_identity_error(error.to_string()))?;
    }
    debug!(
        cache = "miss",
        "compiling dynamically resolved function source"
    );
    let dynamic_compile_span = info_span!("runtime.dynamic_compile", source_kind = "m-file");
    let _dynamic_compile_guard = dynamic_compile_span.enter();
    let known_project_symbols = source_catalog
        .as_ref()
        .map(|catalog| &catalog.symbols)
        .cloned()
        .unwrap_or_default();
    let primary_source = source_table.primary_source();
    let mut frontend = runmat_static_analysis::frontend::analyze_program_with_catalog(
        &ast,
        &LoweringContext::new(&HashMap::new())
            .with_known_project_symbols(&known_project_symbols)
            .with_project_scripts(&companion.project_scripts)
            .with_project_symbol_aliases(&companion.project_symbol_aliases)
            .with_private_functions(
                &companion.private_function_owners,
                &companion.private_function_aliases,
            )
            .with_runmat_extensions_enabled(compat.allows_runmat_extensions())
            .with_top_level_await_enabled(top_level_await_enabled)
            .with_top_level_sources(&source_table.statement_sources)
            .with_primary_source(primary_source),
        source_catalog.as_ref(),
    );
    if let Some(error) = frontend.lowering_failure {
        return Err(build_runtime_error(format!(
            "Could not lower function source '{}': {error}",
            path.display()
        ))
        .with_identifier(
            error
                .identifier
                .as_deref()
                .unwrap_or("RunMat:FunctionLoweringError"),
        )
        .build());
    }
    if let Some(error) = frontend.compile_failure {
        return Err(error.into());
    }
    if path_origin.is_none() {
        if let Some(diagnostic) = frontend.diagnostics.iter().find(|diagnostic| {
            diagnostic.blocks_execution()
                && diagnostic
                    .primary
                    .source
                    .is_none_or(|source| source == primary_source)
        }) {
            let mut error = runmat_vm::CompileError::new(diagnostic.message.clone())
                .with_identifier(diagnostic.code.clone())
                .with_span(diagnostic.primary.span);
            if let Some(source) = diagnostic.primary.source {
                error = error.with_source(source);
            }
            return Err(error.into());
        }
    }
    // Companion definitions are compiled into this executable, but
    // their semantic diagnostics are not a load-time failure of the
    // selected function. The analysis product retains MIR contract
    // diagnostics; actual calls enforce their runtime contract.
    // Parsing, lowering, and bytecode compilation failures above
    // remain fatal, as in the canonical session compiler.
    let mut bytecode = frontend.bytecode.take().ok_or_else(|| {
        build_runtime_error(format!(
            "Canonical frontend produced no bytecode for '{}'",
            path.display()
        ))
        .with_identifier("RunMat:FunctionCompileError")
        .build()
    })?;
    let lowering = frontend.lowering.as_ref().ok_or_else(|| {
        build_runtime_error(format!(
            "Canonical frontend produced no source lowering for '{}'",
            path.display()
        ))
        .with_identifier("RunMat:FunctionCompileError")
        .build()
    })?;
    source_table
        .validate_compiled_sources(&bytecode, &lowering.assembly)
        .map_err(|error| {
            build_runtime_error(error)
                .with_identifier("RunMat:ExecutableSourceIdentity")
                .build()
        })?;
    let dependencies = super::super::dynamic_product_dependencies(&companion.observed_sources);
    let source_map = source_table.source_map;
    super::super::attach_dynamic_function_origins(
        &mut bytecode,
        &revision.program_revision,
        &source_map,
    )
    .map_err(|error| {
        build_runtime_error(error.to_string())
            .with_identifier("RunMat:ExecutableFunctionIdentity")
            .with_source(error)
            .build()
    })?;
    bytecode.bound_functions = bytecode.function_registry.functions.clone();
    let mir = frontend.mir.take().ok_or_else(|| {
        build_runtime_error(format!(
            "Canonical frontend produced no MIR for '{}'",
            path.display()
        ))
        .with_identifier("RunMat:FunctionCompileError")
        .build()
    })?;
    let analysis = frontend.facts.take().ok_or_else(|| {
        build_runtime_error(format!(
            "Canonical frontend produced no analysis for '{}'",
            path.display()
        ))
        .with_identifier("RunMat:FunctionCompileError")
        .build()
    })?;
    crate::ExecutableUnit::retain_vm_layout(&mut bytecode, &lowering.assembly, &mir).map_err(
        |error| {
            build_runtime_error(format!("failed to retain executable VM layout: {error:?}"))
                .with_identifier("RunMat:ExecutableLayout")
                .build()
        },
    )?;
    let unit = crate::ExecutableUnit::new(
        executable_source,
        revision,
        source_map,
        mir,
        analysis,
        bytecode,
    )
    .map_err(|error| {
        build_runtime_error(error)
            .with_identifier("RunMat:ExecutableProduct")
            .build()
    })?;
    Ok(CompiledSource {
        unit,
        primary_source,
        dependencies,
        implicit_constructor,
    })
}

fn source_identity_error(error: String) -> RuntimeError {
    build_runtime_error(error)
        .with_identifier("RunMat:ExecutableSourceIdentity")
        .build()
}

#[allow(clippy::too_many_arguments)]
fn seal_dynamic_product(
    #[cfg(not(target_arch = "wasm32"))]
    evaluator: &super::super::super::source_evaluation::SessionSourceEvaluator,
    unit: crate::ExecutableUnit,
    primary_source: runmat_types::ProgramSourceId,
    dependencies: Arc<[super::super::super::DynamicFunctionDependency]>,
    name: &str,
    phase: &runmat_runtime::user_functions::DynamicFunctionLoadPhase,
    dependency_only: bool,
    implicit_constructor: Option<runmat_types::ClassIdentity>,
    staged_plugin: bool,
) -> Result<CompiledDynamicProduct, RuntimeError> {
    let source_records = Arc::<[runmat_runtime::source_context::ProgramSourceRecord]>::from(
        unit.source_map().runtime_records(),
    );
    let leaf_name = name.rsplit('.').next().unwrap_or(name);
    use runmat_runtime::user_functions::DynamicFunctionLoadPhase as Phase;
    let staged_constructor = staged_plugin
        .then(|| runmat_types::ClassIdentity::new(name))
        .transpose()
        .map_err(|error| source_identity_error(error.to_string()))?;
    let selected_constructor = staged_constructor
        .as_ref()
        .or(implicit_constructor.as_ref());
    let envelope = match (selected_constructor, phase) {
        (Some(class), _) => unit.portable_envelope_for_constructor_source(class, primary_source),
        (
            None,
            Phase::RegisteredConstructorSource(class)
            | Phase::Handle {
                class: Some(class), ..
            },
        ) => {
            let constructors = unit
                .mir()
                .functions
                .values()
                .filter(|metadata| {
                    metadata.source == primary_source
                        && metadata.class_method_owner.as_ref().is_some_and(|owner| {
                            owner.declaring_class == *class
                                && owner.role == runmat_types::ClassMethodRole::Constructor
                        })
                })
                .count();
            if dependency_only && constructors == 0 {
                unit.portable_envelope_for_declaration_source(class, primary_source)
            } else {
                unit.portable_envelope_for_constructor_source(class, primary_source)
            }
        }
        (None, Phase::Handle { class: None, .. }) => {
            let constructors = unit
                .mir()
                .functions
                .values()
                .filter(|metadata| metadata.source == primary_source)
                .filter_map(|metadata| metadata.class_method_owner.as_ref())
                .filter(|owner| {
                    owner.role == runmat_types::ClassMethodRole::Constructor && !owner.is_static
                })
                .map(|owner| owner.declaring_class.clone())
                .collect::<std::collections::BTreeSet<_>>();
            if constructors.len() == 1 {
                unit.portable_envelope_for_constructor_source(
                    constructors
                        .iter()
                        .next()
                        .expect("one checked constructor class"),
                    primary_source,
                )
            } else if constructors.is_empty() {
                unit.portable_envelope_for(Some(leaf_name))
            } else {
                Err("selected source has multiple constructor classes".into())
            }
        }
        (None, Phase::AfterSemantic)
            if package_constructor(&unit, name, primary_source).is_some() =>
        {
            let class = package_constructor(&unit, name, primary_source)
                .expect("checked package class constructor");
            unit.portable_envelope_for_constructor_source(&class, primary_source)
        }
        (None, _) => {
            // A class-qualified lookup can reach its declaration even when
            // that class has no such method. Diagnose the lookup before sealing.
            if let Some((owner, member)) = name.rsplit_once('.') {
                if unit.mir().classes.iter().any(|class| {
                    class.source == primary_source
                        && class.name.display_name().as_deref() == Some(owner)
                        && class.inheritance.direct_superclasses.is_none()
                        && class.inheritance.declared_super_class.is_none()
                        && !class.methods.iter().any(|m| m.name.0 == member)
                }) {
                    return Err(build_runtime_error(format!(
                        "Class '{owner}' has no method '{member}'"
                    ))
                    .with_identifier("MATLAB:noSuchMethodOrField")
                    .build());
                }
            }
            unit.portable_envelope_for(Some(leaf_name))
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    let envelope = envelope.and_then(|mut envelope| {
        evaluator.pin_dynamic_python(&mut envelope.manifest.interop)?;
        Ok(envelope)
    });
    let unit_bytes = envelope
        .and_then(|envelope| {
            envelope
                .canonical_bytes()
                .map_err(|error| error.to_string())
        })
        .map_err(|error| {
            build_runtime_error(error)
                .with_identifier("RunMat:CallableArtifact:ExecutableProduct")
                .build()
        })?;
    let admitted = runmat_vm::admit_executable_unit(&unit_bytes).map_err(|error| {
        build_runtime_error(error.to_string())
            .with_identifier("RunMat:CallableArtifact:ExecutableAdmission")
            .with_source(error)
            .build()
    })?;
    let selection = if let Some(class) = admitted.declaration_class() {
        super::super::super::DynamicDependencyIdentity::DeclarationOnly {
            class: class.clone(),
            program: admitted
                .envelope()
                .manifest
                .identity
                .program
                .identity_digest()
                .map_err(|error| {
                    build_runtime_error(error.to_string())
                        .with_identifier("RunMat:CallableArtifact:ExecutableAdmission")
                        .with_source(error)
                        .build()
                })?,
        }
    } else {
        super::super::super::DynamicDependencyIdentity::Callable(
            admitted.entrypoint_origin().map_err(|error| {
                build_runtime_error(error.to_string())
                    .with_identifier("RunMat:CallableArtifact:ExecutableAdmission")
                    .with_source(error)
                    .build()
            })?,
        )
    };
    let unit_bytes = Arc::<[u8]>::from(unit_bytes);
    let admitted = Rc::new(admitted);
    Ok(CompiledDynamicProduct {
        unit,
        unit_bytes,
        admitted,
        source_records,
        selection,
        dependencies,
        has_implicit_constructor: implicit_constructor.is_some(),
    })
}

#[cfg(windows)]
async fn canonical_companion_search_root(
    origin: &runmat_runtime::builtins::common::path_search::FileCandidateOrigin,
    discovery: &super::super::super::compile::CompanionSourceDiscovery,
) -> Result<Option<std::path::PathBuf>, RuntimeError> {
    use runmat_runtime::builtins::common::path_search::FileCandidateOrigin;
    let FileCandidateOrigin::SearchRoot { access_root, .. } = origin else {
        return Ok(None);
    };
    let needs_canonical_root = discovery.statements.iter().any(|entry| {
        entry
            .source
            .as_ref()
            .and_then(|source| source.fullpath_name.as_deref())
            .is_some_and(|full| Path::new(full).strip_prefix(access_root).is_err())
    });
    if !needs_canonical_root {
        return Ok(None);
    }
    // Project discovery can issue verbatim Windows paths. Resolve the selected
    // root through its filesystem owner before comparing those captured paths.
    runmat_filesystem::canonicalize_async(access_root)
        .await
        .map(Some)
        .map_err(|error| {
            build_runtime_error(format!(
                "Could not resolve selected source root '{}': {error}",
                access_root.display()
            ))
            .with_identifier("RunMat:ExecutableSourceIdentity")
            .with_source(error)
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build()
        })
}

/// A package class file that declares its own constructor, selected by its
/// qualified name. The classdef was qualified with that name at admission.
fn package_constructor(
    unit: &crate::ExecutableUnit,
    name: &str,
    primary_source: runmat_types::ProgramSourceId,
) -> Option<runmat_types::ClassIdentity> {
    if !name.contains('.') {
        return None;
    }
    let class = runmat_types::ClassIdentity::new(name).ok()?;
    unit.mir()
        .functions
        .values()
        .any(|metadata| {
            metadata.source == primary_source
                && metadata.class_method_owner.as_ref().is_some_and(|owner| {
                    owner.declaring_class == class
                        && owner.role == runmat_types::ClassMethodRole::Constructor
                })
        })
        .then_some(class)
}
