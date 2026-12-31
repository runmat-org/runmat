use crate::hir::{FunctionArgumentValidation, BUILD_TOOL_NAME};
use crate::{
    AssignmentCreationPolicy, AssignmentShapePolicy, BindingId, BindingName, BindingOwner,
    BindingResolution, BindingRole, BindingStorage, BuiltinId, CallKind, CallResolution,
    CallSyntax, CapturedBinding, ClassArgumentBlock, ClassDeclaration, ClassId, ClassIdentity,
    ClassKind, ClassPropertyDefault, ClassResolution, CommandArgument, DefPath, DefPathSegment,
    EntrypointId, EntrypointName, EntrypointOrigin, EntrypointPolicy, EnumerationDeclaration,
    EventDeclaration, ExprId, FunctionAbi, FunctionId, FunctionKind, FunctionModifiers,
    FunctionName, FunctionOutputArity, FunctionResolution, HirAssembly, HirBinding, HirBlock,
    HirCall, HirCallableRef, HirClass, HirCommandCall, HirEntrypoint, HirError, HirExpr,
    HirExprKind, HirFunction, HirImport, HirIndex, HirModule, HirPlace, HirStmt as HirStmtNode,
    HirStmtKind, ImportResolution, IndexComponent, IndexKind, IndexResultContext,
    IndexingSemantics, InheritanceDeclaration, LoweringContext, LoweringResult, MemberAccess,
    MemberName, MethodDeclaration, ModuleId, OperatorKind, PackageName, PlaceMutation,
    PlaceMutationKind, PropertyDeclaration, QualifiedName, ReferenceKind, ReferenceResolution,
    RequestedOutputCount, SourceUnitKind, Span, StmtId, StringLiteral, SymbolName,
    WorkspaceExportPolicy, WorkspaceVisibility, AWAIT_EXTENSION_NAME, NARGIN_BUILTIN_NAME,
    NARGOUT_BUILTIN_NAME, RUN_BUILTIN_NAME, SPAWN_EXTENSION_NAME,
};
use runmat_parser::{BinOp, Expr as AstExpr, Program as AstProgram, Stmt as AstStmt, UnOp};
use runmat_types::{
    FunctionArgDefaultValue, FunctionArgDim, FunctionArgRangeInclusivity, FunctionArgSizeSpec,
    FunctionArgValidationLiteral, FunctionArgValidator, ProgramSourceId,
};
use std::collections::{BTreeMap, HashMap, HashSet};

mod arguments;
mod function_inputs;
mod static_member;
mod subscript_chain;

const IDENT_AWAIT_EXTENSION_DISABLED: &str = "RunMat:AwaitExtensionDisabled";
const IDENT_AWAIT_CONTEXT_INVALID: &str = "RunMat:AwaitContextInvalid";
const IDENT_SPAWN_EXTENSION_DISABLED: &str = "RunMat:SpawnExtensionDisabled";
const IDENT_SPAWN_LEXICAL_CAPTURE_UNSUPPORTED: &str = "RunMat:SpawnLexicalCaptureUnsupported";
const IDENT_ISOLATED_LEXICAL_CAPTURE_UNSUPPORTED: &str = "RunMat:IsolatedLexicalCaptureUnsupported";
const IDENT_CLASS_PROPERTY_ATTRIBUTE_CONFLICT: &str = "RunMat:ClassPropertyAttributeConflict";
const IDENT_CLASS_METHOD_ATTRIBUTE_CONFLICT: &str = "RunMat:ClassMethodAttributeConflict";
const IDENT_CLASS_EVENT_ATTRIBUTE_INVALID: &str = "RunMat:ClassEventAttributeInvalid";
const IDENT_CLASS_ACCESS_VALUE_INVALID: &str = "RunMat:ClassAccessValueInvalid";
const IDENT_CLASS_SELF_INHERITANCE_INVALID: &str = "RunMat:ClassSelfInheritanceInvalid";
const IDENT_CLASS_MEMBER_DUPLICATE: &str = "RunMat:ClassMemberDuplicate";
const IDENT_CLASS_MEMBER_NAME_CONFLICT: &str = "RunMat:ClassMemberNameConflict";
const IDENT_IMPORT_AMBIGUOUS: &str = "RunMat:ImportAmbiguous";
const IDENT_IMPORT_DUPLICATE: &str = "RunMat:ImportDuplicate";
const IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN: &str = "RunMat:FunctionArgumentValidationUnknown";
const IDENT_FUNCTION_ARGUMENT_VALIDATION_DUPLICATE: &str =
    "RunMat:FunctionArgumentValidationDuplicate";
const IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED: &str =
    "RunMat:FunctionArgumentValidationUnsupported";
const IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR: &str =
    "RunMat:FunctionArgumentValidationUnknownValidator";
const IDENT_FUNCTION_ARGUMENT_DEFAULT_UNSUPPORTED: &str =
    "RunMat:FunctionArgumentDefaultUnsupported";

fn authored_call_arguments(args: &[AstExpr]) -> runmat_types::AuthoredCallLayout {
    runmat_types::AuthoredCallLayout::from_syntax(
        args.iter()
            .map(|arg| matches!(arg, AstExpr::NameValueArg(..))),
    )
}

fn class_method_role(
    class_name: &str,
    method_name: &str,
    is_static: bool,
) -> runmat_types::ClassMethodRole {
    if !is_static && class_name.rsplit('.').next() == Some(method_name) {
        runmat_types::ClassMethodRole::Constructor
    } else {
        runmat_types::ClassMethodRole::Ordinary
    }
}

#[derive(Clone)]
struct ScopeFrame {
    owner: BindingOwner,
    bindings: HashMap<String, BindingId>,
    workspace_visibility: WorkspaceVisibility,
    external_bindings_visible: bool,
}

struct LoweringCtx {
    assembly: HirAssembly,
    hir_index: HirIndex,
    module: ModuleId,
    next_expr: usize,
    next_stmt: usize,
    next_function: usize,
    next_class: usize,
    next_parallel_region: HashMap<FunctionId, u32>,
    scopes: Vec<ScopeFrame>,
    function_modifiers: Vec<FunctionModifiers>,
    top_level_await: Vec<bool>,
    runmat_extensions_enabled: bool,
    top_level_await_enabled: bool,
    function_names: HashMap<String, FunctionId>,
    module_function_names: HashMap<ModuleId, HashMap<String, FunctionId>>,
    local_function_name_scopes: Vec<HashMap<String, FunctionId>>,
    function_import_scopes: Vec<Vec<HirImport>>,
    class_names: HashMap<String, ClassId>,
    class_identities: HashMap<ClassId, ClassIdentity>,
    output_checks: Vec<AstStmt>,
    active_class_method: Option<(FunctionId, ClassIdentity, Option<String>)>,
    scoped_functions: Option<(FunctionId, HashMap<String, FunctionId>)>,
    external_function_names: HashMap<String, FunctionId>,
    project_scripts: HashSet<String>,
    known_project_symbols: HashSet<String>,
    private_function_owners: HashMap<String, String>,
    private_function_aliases: HashMap<String, HashMap<String, String>>,
    private_alias_stack: Vec<HashMap<String, String>>,
    private_owner_stack: Vec<String>,
    local_function_output_arities: HashMap<FunctionId, FunctionOutputArity>,
    external_function_output_arities: HashMap<FunctionId, FunctionOutputArity>,
    captures: HashMap<FunctionId, Vec<CapturedBinding>>,
    external_class_declarations: Vec<runmat_types::ExternalClassDeclaration>,
    selected_bare_calls: Vec<runmat_builtins::BuiltinCatalogIdentity>,
}

struct LowerFunctionSpec<'a> {
    id: FunctionId,
    name: &'a str,
    inputs: &'a runmat_parser::FunctionInputDeclarations,
    outputs: &'a [String],
    body: &'a [AstStmt],
    span: Span,
    kind: FunctionKind,
    modifiers: FunctionModifiers,
    parent: Option<FunctionId>,
    enclosing_class: Option<ClassId>,
}

#[derive(Default)]
struct FolderMethods<'a> {
    declared: HashMap<Span, (&'a AstStmt, ModuleId)>,
    implicit: Vec<(&'a AstStmt, ModuleId)>,
}

pub fn lower(prog: &AstProgram, context: &LoweringContext<'_>) -> Result<LoweringResult, HirError> {
    let (assembly, hir_index) = LoweringCtx::lower_program(prog, context)?;
    Ok(LoweringResult {
        assembly,
        hir_index,
    })
}

impl LoweringCtx {
    fn class_for_id(&self, id: ClassId) -> Option<&HirClass> {
        self.assembly
            .classes
            .iter()
            .find(|class| class.declaration.id == id)
    }

    fn class_has_public_static_property(&self, class_name: &str, property_name: &str) -> bool {
        if let Some(class_id) = self.class_id_for_name(class_name) {
            if let Some(class_def) = self.class_for_id(class_id) {
                if class_def.declaration.properties.iter().any(|property| {
                    property.name.0 == property_name
                        && property.attributes.is_static
                        && matches!(property.attributes.get_access, MemberAccess::Public)
                        && matches!(property.attributes.access, MemberAccess::Public)
                }) {
                    return true;
                }
            }
        }
        self.external_class_declaration(class_name)
            .is_some_and(|class| {
                class
                    .properties
                    .iter()
                    .find(|property| property.name.0 == property_name)
                    .is_some_and(|property| {
                        property.attributes.is_static
                            && property.attributes.get_access == MemberAccess::Public
                            && property.attributes.access == MemberAccess::Public
                    })
            })
    }

    fn external_class_declaration(
        &self,
        name: &str,
    ) -> Option<runmat_types::ExternalClassDeclaration> {
        self.external_class_declarations
            .iter()
            .find(|declaration| declaration.name.display_name().as_deref() == Some(name))
            .cloned()
            .or_else(|| {
                runmat_types::ClassIdentity::new(name)
                    .ok()
                    .and_then(|identity| runmat_builtins::standard_class_declaration(&identity))
            })
    }

    fn class_id_for_name(&self, name: &str) -> Option<ClassId> {
        if let Some(id) = self.class_names.get(name) {
            return Some(*id);
        }
        self.class_id_for_unqualified_name(name)
    }

    fn class_id_for_unqualified_name(&self, name: &str) -> Option<ClassId> {
        if let Some(id) = self.class_names.get(name) {
            return Some(*id);
        }
        self.assembly
            .classes
            .iter()
            .find(|class| {
                class.declaration.name.0.len() == 1 && class.declaration.name.0[0].0 == name
            })
            .map(|class| class.declaration.id)
    }

    fn qualified_name_string(name: &QualifiedName) -> String {
        name.0
            .iter()
            .map(|segment| segment.0.as_str())
            .collect::<Vec<_>>()
            .join(".")
    }

    fn explicit_candidate_is_resolvable(&self, qualified: &QualifiedName) -> bool {
        // An exact JVM import supplies a complete name for the adapter to
        // resolve at execution. A wildcard alone cannot establish membership.
        self.wildcard_candidate_is_resolvable(qualified)
            || (qualified.0.len() >= 3 && matches!(qualified.0[0].0.as_str(), "java" | "javax"))
    }

    fn wildcard_candidate_is_resolvable(&self, qualified: &QualifiedName) -> bool {
        qualified.display_name().as_deref().is_some_and(is_builtin)
            || self
                .known_project_symbols
                .contains(&Self::qualified_name_string(qualified))
            || self.source_class_static_method_exists(qualified)
    }

    fn source_class_static_method_exists(&self, qualified: &QualifiedName) -> bool {
        if qualified.0.len() < 2 {
            return false;
        }
        let method_name = qualified.0[qualified.0.len() - 1].0.as_str();
        let class_segments = &qualified.0[..qualified.0.len() - 1];
        self.assembly.classes.iter().any(|class| {
            class.declaration.name.0.len() == class_segments.len()
                && class
                    .declaration
                    .name
                    .0
                    .iter()
                    .zip(class_segments.iter())
                    .all(|(a, b)| a.0 == b.0)
                && class
                    .declaration
                    .methods
                    .iter()
                    .any(|method| method.is_static && method.name.0 == method_name)
        })
    }

    fn wildcard_import_candidate(import_path: &QualifiedName, name: &str) -> QualifiedName {
        let mut segments = import_path.0.clone();
        segments.push(SymbolName(name.to_string()));
        QualifiedName(segments)
    }

    fn lower_program(
        prog: &AstProgram,
        context: &LoweringContext<'_>,
    ) -> Result<(HirAssembly, HirIndex), HirError> {
        if !context.top_level_sources.is_empty()
            && context.top_level_sources.len() != prog.body.len()
        {
            return Err(HirError::new(
                "top-level source provenance does not match the statement count",
            ));
        }
        if !context.top_level_sources.is_empty() && context.primary_source.is_none() {
            return Err(HirError::new(
                "source-bearing statements require an admitted primary source",
            ));
        }
        let primary_source = context.primary_source.unwrap_or(ProgramSourceId(0));
        let source_for = |ordinal: usize| {
            context
                .top_level_sources
                .get(ordinal)
                .copied()
                .unwrap_or(primary_source)
        };
        let primary_unit = if context.repl_submission {
            SourceUnitKind::ReplSubmission
        } else if matches!(prog.body.first(), Some(AstStmt::Function { .. })) {
            SourceUnitKind::FunctionFile
        } else {
            SourceUnitKind::ScriptFile
        };
        let mut source_units = BTreeMap::from([(primary_source, primary_unit)]);
        for (ordinal, stmt) in prog.body.iter().enumerate() {
            let source = source_for(ordinal);
            source_units.entry(source).or_insert_with(|| match stmt {
                AstStmt::Function { .. } => SourceUnitKind::FunctionFile,
                AstStmt::ClassDef { .. } => SourceUnitKind::ClassFile,
                _ => SourceUnitKind::ScriptFile,
            });
        }
        let mut ctx = Self {
            assembly: HirAssembly {
                bound_function_modifiers: context
                    .function_modifiers
                    .iter()
                    .map(|(id, value)| (*id, value.clone()))
                    .collect(),
                primary_source: context.primary_source,
                ..HirAssembly::default()
            },
            hir_index: HirIndex::default(),
            module: ModuleId(0),
            next_expr: 0,
            next_stmt: 0,
            next_function: 0,
            next_class: 0,
            next_parallel_region: HashMap::new(),
            scopes: Vec::new(),
            function_modifiers: Vec::new(),
            top_level_await: Vec::new(),
            runmat_extensions_enabled: context.runmat_extensions_enabled,
            top_level_await_enabled: context.top_level_await_enabled,
            function_names: HashMap::new(),
            module_function_names: HashMap::new(),
            local_function_name_scopes: Vec::new(),
            function_import_scopes: Vec::new(),
            class_names: HashMap::new(),
            class_identities: HashMap::new(),
            output_checks: Vec::new(),
            active_class_method: None,
            scoped_functions: context
                .scoped_functions
                .map(|(id, names)| (id, names.clone())),
            external_function_names: context.bound_functions.clone(),
            project_scripts: context.project_scripts.clone(),
            known_project_symbols: context.known_project_symbols.clone(),
            private_function_owners: context.private_function_owners.clone(),
            private_function_aliases: context.private_function_aliases.clone(),
            private_alias_stack: Vec::new(),
            private_owner_stack: Vec::new(),
            local_function_output_arities: HashMap::new(),
            external_function_output_arities: context.function_output_arities.clone(),
            captures: HashMap::new(),
            external_class_declarations: context.external_class_declarations.to_vec(),
            selected_bare_calls: context.selected_bare_calls.to_vec(),
        };

        let mut modules_by_source = BTreeMap::new();
        for (source, source_unit) in source_units {
            let id = ModuleId(ctx.assembly.modules.len());
            modules_by_source.insert(source, id);
            ctx.assembly.modules.push(HirModule {
                id,
                name: QualifiedName(vec![SymbolName("main".into())]),
                source_id: source,
                source_unit,
                imports: Vec::new(),
                top_level_functions: Vec::new(),
                classes: Vec::new(),
                synthetic_entry_function: None,
                script_sections: if source == primary_source {
                    prog.sections
                        .iter()
                        .map(|section| crate::HirScriptSection {
                            ordinal: section.ordinal,
                            title: section.title.clone(),
                            marker_span: section.marker_span,
                            body_span: section.body_span,
                        })
                        .collect()
                } else {
                    Vec::new()
                },
            });
        }
        let module_for = |ordinal: usize| modules_by_source[&source_for(ordinal)];

        let mut bound_methods = HashSet::new();
        let mut linked_classes = HashMap::new();
        for &(class, method) in context.class_folder_methods {
            let (
                Some(AstStmt::ClassDef { name, members, .. }),
                Some(
                    file @ AstStmt::Function {
                        name: qualified,
                        inputs,
                        outputs,
                        ..
                    },
                ),
            ) = (prog.body.get(class), prog.body.get(method))
            else {
                return Err(HirError::new("Invalid class folder method binding"));
            };
            let leaf = qualified.rsplit('.').next().unwrap_or(qualified);
            let linked = linked_classes
                .entry(class)
                .or_insert_with(FolderMethods::default);
            for member in members {
                let runmat_parser::ClassMember::Methods {
                    attributes, body, ..
                } = member
                else {
                    continue;
                };
                if attributes
                    .iter()
                    .any(|a| a.name.eq_ignore_ascii_case("Abstract"))
                {
                    continue;
                }
                for decl in body {
                    let (expr, nout) = match decl {
                        AstStmt::Assign(_, expr, ..) => (expr, 1),
                        AstStmt::MultiAssign(lhs, expr, ..) => (expr, lhs.len()),
                        AstStmt::ExprStmt(expr, ..) => (expr, 0),
                        _ => continue,
                    };
                    let (called, args) = match expr {
                        AstExpr::FuncCall(called, args, _) => (called, args),
                        AstExpr::Index(base, args, _) => {
                            let AstExpr::Ident(called, _) = base.as_ref() else {
                                continue;
                            };
                            (called, args)
                        }
                        _ => continue,
                    };
                    if called != leaf {
                        continue;
                    }
                    if inputs.signature.len() != args.len()
                        || outputs.len() != nout
                        || !args.iter().all(|arg| matches!(arg, AstExpr::Ident(..)))
                    {
                        return Err(HirError::new(format!(
                            "Method signature disagrees with {name}.{leaf}"
                        ))
                        .with_span(decl.span()));
                    }
                    if linked
                        .declared
                        .insert(decl.span(), (file, module_for(method)))
                        .is_some()
                    {
                        return Err(HirError::new(format!(
                            "Ambiguous method file for {name}.{leaf}"
                        ))
                        .with_span(decl.span()));
                    }
                    bound_methods.insert(method);
                    ctx.assembly.modules[module_for(method).0].source_unit =
                        SourceUnitKind::ClassFolderMethodFile;
                }
            }
            // Methods without prototypes in the class file have default
            // attributes. Their bodies still belong to their own source file.
            if bound_methods.insert(method) {
                linked.implicit.push((file, module_for(method)));
                ctx.assembly.modules[module_for(method).0].source_unit =
                    SourceUnitKind::ClassFolderMethodFile;
            }
        }

        for (ordinal, stmt) in prog.body.iter().enumerate() {
            if bound_methods.contains(&ordinal) {
                continue;
            }
            ctx.module = module_for(ordinal);
            if let AstStmt::Function {
                name,
                outputs,
                span,
                ..
            } = stmt
            {
                let id = ctx.reserve_module_function(name, outputs, *span)?;
                ctx.assembly.modules[ctx.module.0]
                    .top_level_functions
                    .push(id);
            }
            if let AstStmt::ClassDef { name, .. } = stmt {
                let _ = ctx.reserve_class_name(name);
            }
        }

        for (alias, target) in context.project_symbol_aliases {
            if !ctx.function_names.contains_key(alias) {
                if let Some(target_id) = ctx.function_names.get(target).copied() {
                    ctx.function_names.insert(alias.clone(), target_id);
                }
            }
            if !ctx.class_names.contains_key(alias) {
                if let Some(target_id) = ctx.class_names.get(target).copied() {
                    ctx.class_names.insert(alias.clone(), target_id);
                }
            }
        }

        for (ordinal, stmt) in prog.body.iter().enumerate() {
            if bound_methods.contains(&ordinal) {
                continue;
            }
            ctx.module = module_for(ordinal);
            let imports = &mut ctx.assembly.modules[ctx.module.0].imports;
            let first = imports.len();
            collect_scope_imports(std::slice::from_ref(stmt), imports);
            ctx.hir_index.imports.extend(
                imports[first..]
                    .iter()
                    .cloned()
                    .map(|import| ImportResolution { import }),
            );
        }
        for module in &ctx.assembly.modules {
            validate_semantic_imports(&module.imports)?;
        }

        for (ordinal, stmt) in prog.body.iter().enumerate() {
            if bound_methods.contains(&ordinal) {
                continue;
            }
            ctx.module = module_for(ordinal);
            match stmt {
                AstStmt::Function {
                    name,
                    inputs,
                    outputs,
                    body,
                    isolated,
                    is_async,
                    span,
                } => {
                    let id = ctx.module_function_names[&ctx.module][name];
                    let function = ctx.lower_function(LowerFunctionSpec {
                        id,
                        name,
                        inputs,
                        outputs,
                        body,
                        span: *span,
                        kind: FunctionKind::Named,
                        modifiers: FunctionModifiers {
                            isolated: *isolated,
                            is_async: *is_async,
                        },
                        parent: None,
                        enclosing_class: None,
                    })?;
                    ctx.assembly.functions.push(function);
                }
                AstStmt::ClassDef {
                    attributes,
                    name,
                    super_class,
                    direct_superclasses,
                    members,
                    span,
                } => {
                    let class = ctx.lower_class(
                        attributes,
                        name,
                        super_class.as_deref(),
                        direct_superclasses.as_ref(),
                        members,
                        linked_classes.get(&ordinal),
                        *span,
                    )?;
                    ctx.assembly.classes.push(class);
                }
                _ => {}
            }
        }

        let executable: Vec<_> = prog
            .body
            .iter()
            .filter(|stmt| !matches!(stmt, AstStmt::Function { .. } | AstStmt::ClassDef { .. }))
            .collect();
        if !executable.is_empty() {
            ctx.module = modules_by_source[&primary_source];
            let entry_function = ctx.take_function_id();
            ctx.assembly.modules[ctx.module.0].synthetic_entry_function = Some(entry_function);
            ctx.assembly.entrypoints.push(HirEntrypoint {
                id: EntrypointId(ctx.assembly.entrypoints.len()),
                name: Some(EntrypointName("main".into())),
                target: entry_function,
                origin: EntrypointOrigin::SourcePath,
                policy: EntrypointPolicy {
                    workspace_export: WorkspaceExportPolicy::ExportTopLevelBindings,
                    top_level_await: context.top_level_await_enabled,
                },
            });
            let body = ctx.with_private_alias_scope_for_function("main", |ctx| {
                ctx.with_scope(
                    entry_function,
                    WorkspaceVisibility::TopLevel,
                    FunctionModifiers::default(),
                    ctx.top_level_await_enabled,
                    |ctx| {
                        ctx.seed_existing_workspace_bindings(context.variables, entry_function);
                        ctx.lower_stmt_refs(&executable)
                    },
                )
            })?;
            let locals = ctx.binding_ids_for_owner(entry_function);
            ctx.assembly.functions.push(HirFunction {
                imports: ctx.scoped_imports().to_vec(),
                source_text: None,
                id: entry_function,
                module: ctx.module,
                parent: None,
                enclosing_class: None,
                name: FunctionName("main".into()),
                kind: FunctionKind::SyntheticEntrypoint,
                params: vec![],
                outputs: vec![],
                abi: FunctionAbi::default(),
                argument_validations: vec![],
                locals,
                captures: vec![],
                modifiers: FunctionModifiers::default(),
                body,
                span: prog
                    .body
                    .first()
                    .map(AstStmt::span)
                    .unwrap_or(Span { start: 0, end: 0 }),
            });
        }

        Ok((ctx.assembly, ctx.hir_index))
    }

    fn reserve_module_function(
        &mut self,
        name: &str,
        outputs: &[String],
        span: Span,
    ) -> Result<FunctionId, HirError> {
        let source = &self.assembly.modules[self.module.0];
        // REPL names are published on command commit. During lowering they
        // are visible through their own module, not to companion file bodies.
        let primary = matches!(source.source_unit, SourceUnitKind::FunctionFile)
            && source.top_level_functions.is_empty();
        let id = self.take_function_id();
        let names = self.module_function_names.entry(self.module).or_default();
        if names.insert(name.to_owned(), id).is_some() {
            return Err(HirError::new(format!(
                "function '{name}' is declared twice in one source"
            ))
            .with_identifier("RunMat:DuplicateFunctionInSource")
            .with_span(span));
        }
        if primary {
            if self.function_names.insert(name.to_owned(), id).is_some() {
                return Err(HirError::new(format!(
                    "multiple selected source files publish function '{name}'"
                ))
                .with_identifier("RunMat:AmbiguousFunctionSource")
                .with_span(span));
            }
            // The composer qualifies only the primary declaration. Retain
            // its authored leaf spelling for recursive calls in that file.
            if let Some((_, leaf)) = name.rsplit_once('.') {
                names.insert(leaf.to_owned(), id);
            }
        }
        self.local_function_output_arities
            .insert(id, FunctionOutputArity::from_declared_outputs(outputs));
        Ok(id)
    }

    fn reserve_local_function_name_with_outputs(
        &mut self,
        name: &str,
        outputs: &[String],
    ) -> FunctionId {
        let id = if let Some(id) = self
            .local_function_name_scopes
            .last()
            .and_then(|scope| scope.get(name))
            .copied()
        {
            id
        } else {
            let id = self.take_function_id();
            self.local_function_name_scopes
                .last_mut()
                .expect("local function scope must exist while lowering a function")
                .insert(name.to_string(), id);
            id
        };
        self.local_function_output_arities
            .insert(id, FunctionOutputArity::from_declared_outputs(outputs));
        id
    }

    fn local_function_id_in_current_scope(&self, name: &str) -> Option<FunctionId> {
        self.local_function_name_scopes
            .last()
            .and_then(|scope| scope.get(name))
            .copied()
    }

    fn private_owner_scope_for_function_name(name: &str) -> String {
        if let Some((owner, _)) = name.split_once(".__private__.") {
            return owner.to_string();
        }
        name.rsplit_once('.')
            .map(|(owner, _)| owner.to_string())
            .unwrap_or_default()
    }

    fn with_private_alias_scope_for_function<T>(
        &mut self,
        function_name: &str,
        f: impl FnOnce(&mut Self) -> Result<T, HirError>,
    ) -> Result<T, HirError> {
        let owner_scope = Self::private_owner_scope_for_function_name(function_name);
        let mut aliases = self.private_alias_stack.last().cloned().unwrap_or_default();
        if let Some(scoped_aliases) = self.private_function_aliases.get(&owner_scope) {
            aliases.extend(scoped_aliases.clone());
        }
        self.private_alias_stack.push(aliases);
        self.private_owner_stack.push(owner_scope);
        let result = f(self);
        self.private_owner_stack.pop();
        self.private_alias_stack.pop();
        result
    }

    fn current_private_owner_scope(&self) -> &str {
        self.private_owner_stack
            .last()
            .map(String::as_str)
            .unwrap_or("")
    }

    fn private_function_is_visible_in_current_scope(&self, display_name: &str) -> bool {
        match self.private_function_owners.get(display_name) {
            Some(owner) => owner == self.current_private_owner_scope(),
            None => true,
        }
    }

    fn resolve_scoped_function_name(&self, name: &str) -> Option<FunctionId> {
        if let Some(function) = self
            .local_function_name_scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
        {
            return Some(function);
        }
        if let Some(function) = self
            .module_function_names
            .get(&self.module)
            .and_then(|names| names.get(name))
            .copied()
        {
            return Some(function);
        }
        if let Some(target_name) = self
            .private_alias_stack
            .last()
            .and_then(|aliases| aliases.get(name))
        {
            // A private target is published either as the primary function of
            // its own source or as a function declared in the current source.
            if let Some(function) = self
                .module_function_names
                .get(&self.module)
                .and_then(|names| names.get(target_name))
                .or_else(|| self.function_names.get(target_name))
            {
                return Some(*function);
            }
        }
        let function = self.function_names.get(name).copied()?;
        self.private_function_is_visible_in_current_scope(name)
            .then_some(function)
    }

    fn take_function_id(&mut self) -> FunctionId {
        let id = FunctionId(self.next_function);
        self.next_function += 1;
        id
    }

    fn reserve_class_name(&mut self, name: &str) -> ClassId {
        if let Some(id) = self.class_names.get(name) {
            return *id;
        }
        let id = ClassId(self.next_class);
        self.next_class += 1;
        self.class_names.insert(name.to_string(), id);
        id
    }

    fn alloc_binding_id(&self) -> BindingId {
        BindingId(self.assembly.bindings.len())
    }

    fn alloc_expr_id(&mut self) -> ExprId {
        let id = ExprId(self.next_expr);
        self.next_expr += 1;
        id
    }

    fn alloc_stmt_id(&mut self) -> StmtId {
        let id = StmtId(self.next_stmt);
        self.next_stmt += 1;
        id
    }

    fn alloc_parallel_region_id(&mut self) -> runmat_types::ParallelRegionId {
        let BindingOwner::Function(function) = self.current_scope().owner else {
            unreachable!("parallel statements require a function scope")
        };
        let ordinal = self.next_parallel_region.entry(function).or_default();
        let id = runmat_types::ParallelRegionId(runmat_types::RegionId {
            function: runmat_types::ProgramFunctionId(
                u32::try_from(function.0).expect("HIR function IDs must fit portable u32 identity"),
            ),
            ordinal: *ordinal,
        });
        *ordinal += 1;
        id
    }

    fn with_scope<T>(
        &mut self,
        owner: FunctionId,
        workspace_visibility: WorkspaceVisibility,
        modifiers: FunctionModifiers,
        top_level_await: bool,
        f: impl FnOnce(&mut Self) -> Result<T, HirError>,
    ) -> Result<T, HirError> {
        self.scopes.push(ScopeFrame {
            owner: BindingOwner::Function(owner),
            bindings: HashMap::new(),
            workspace_visibility,
            external_bindings_visible: false,
        });
        self.function_modifiers.push(modifiers);
        self.top_level_await.push(top_level_await);
        let result = f(self);
        self.top_level_await.pop();
        self.function_modifiers.pop();
        self.scopes.pop();
        result
    }

    fn lower_class_default(&mut self, expr: &AstExpr) -> Result<HirExpr, HirError> {
        // A class declaration need not contain a callable or script entrypoint.
        // Its defaults still require a semantic scope for catalog constants and
        // references; that scope belongs to the module, not a fabricated body.
        self.scopes.push(ScopeFrame {
            owner: BindingOwner::Module(self.module),
            bindings: HashMap::new(),
            workspace_visibility: WorkspaceVisibility::TopLevel,
            external_bindings_visible: false,
        });
        let result = self.lower_expr_semantic(expr);
        self.scopes.pop();
        result
    }

    fn current_allows_await(&self) -> bool {
        self.function_modifiers
            .last()
            .map(|modifiers| modifiers.is_async)
            .unwrap_or(false)
            || self.top_level_await.last().copied().unwrap_or(false)
    }

    fn bound_super_caller(&self, parsed: &str, span: Span) -> Result<ClassIdentity, HirError> {
        let Some((function, declared, _)) = &self.active_class_method else {
            return Err(HirError::new("super call has no enclosing class method").with_span(span));
        };
        if !self.scopes.last().is_some_and(
            |scope| matches!(&scope.owner, BindingOwner::Function(owner) if owner == function),
        ) {
            return Err(
                HirError::new("super call escapes its enclosing class method").with_span(span),
            );
        }
        let parsed = ClassIdentity::new(parsed.to_string())
            .map_err(|error| HirError::new(error.to_string()).with_span(span))?;
        let parsed_name = parsed.qualified_name();
        let declared_name = declared.qualified_name();
        if parsed != *declared
            && (parsed_name.0.len() != 1 || parsed_name.0.first() != declared_name.0.last())
        {
            return Err(
                HirError::new("super call disagrees with its enclosing class").with_span(span),
            );
        }
        Ok(declared.clone())
    }

    fn spawn_arg_captures_lexical_binding(&self, arg: &HirExpr) -> bool {
        match &arg.kind {
            HirExprKind::AnonymousFunction(function_id) => self
                .assembly
                .functions
                .iter()
                .find(|function| function.id == *function_id)
                .map(|function| !function.captures.is_empty())
                .unwrap_or(false),
            _ => false,
        }
    }

    fn external_function(&self, name: &str) -> Option<&FunctionId> {
        if let Some((owner, names)) = &self.scoped_functions {
            if self
                .scopes
                .last()
                .is_some_and(|scope| scope.owner == BindingOwner::Function(*owner))
            {
                if let Some(id) = names.get(name) {
                    return Some(id);
                }
            }
        }
        self.external_function_names.get(name)
    }

    fn current_scope(&self) -> &ScopeFrame {
        self.scopes.last().expect("semantic lowering scope")
    }

    fn current_scope_mut(&mut self) -> &mut ScopeFrame {
        self.scopes.last_mut().expect("semantic lowering scope")
    }

    fn define_binding(
        &mut self,
        name: &str,
        role: BindingRole,
        storage: BindingStorage,
        span: Span,
    ) -> BindingId {
        if let Some(id) = self.current_scope().bindings.get(name) {
            return *id;
        }
        let id = self.alloc_binding_id();
        let owner = self.current_scope().owner;
        let workspace_visibility = if role == BindingRole::ImplicitAns {
            WorkspaceVisibility::ImplicitAns
        } else {
            self.current_scope().workspace_visibility.clone()
        };
        self.current_scope_mut()
            .bindings
            .insert(name.to_string(), id);
        self.assembly.bindings.push(HirBinding {
            id,
            owner,
            name: BindingName(name.to_string()),
            role,
            storage,
            workspace_visibility,
            declared_span: span,
        });
        self.hir_index.bindings.push(BindingResolution {
            name: BindingName(name.to_string()),
            binding: id,
            owner,
            span,
        });
        id
    }

    fn binding_for_read(&mut self, name: &str, span: Span) -> Option<BindingId> {
        let binding = self.lookup_binding(name)?;
        self.record_capture_if_outer(binding);
        self.hir_index.references.push(ReferenceResolution {
            name: SymbolName(name.to_string()),
            kind: ReferenceKind::Binding(binding),
            span,
        });
        Some(binding)
    }

    fn binding_or_external_for_read(&mut self, name: &str, span: Span) -> Option<BindingId> {
        if let Some(binding) = self.binding_for_read(name, span) {
            return Some(binding);
        }
        if !self.current_scope().external_bindings_visible {
            return None;
        }
        Some(self.define_external_binding_for_read(name, span))
    }

    fn define_external_binding_for_read(&mut self, name: &str, span: Span) -> BindingId {
        let binding = self.define_binding(
            name,
            BindingRole::ExternalWorkspace,
            BindingStorage::Lexical,
            span,
        );
        self.hir_index.references.push(ReferenceResolution {
            name: SymbolName(name.to_string()),
            kind: ReferenceKind::Binding(binding),
            span,
        });
        binding
    }

    fn mark_external_bindings_visible(&mut self) {
        self.current_scope_mut().external_bindings_visible = true;
    }

    fn stmt_expr_call_exposes_external_bindings(
        &self,
        expr: &AstExpr,
    ) -> Result<Option<runmat_builtins::BuiltinWorkspaceEffect>, HirError> {
        if self.current_scope().external_bindings_visible {
            return Ok(None);
        }
        let (call_name, lexical_bindings_apply, span) = match expr {
            AstExpr::Ident(name, span) | AstExpr::FuncCall(name, _, span) => {
                (name.as_str(), true, *span)
            }
            AstExpr::CommandCall(name, _, span) => (name.as_str(), false, *span),
            _ => return Ok(None),
        };

        let Some(semantics) = runmat_builtins::builtin_catalog_entry_by_name(call_name)
            .map(|entry| entry.legacy_semantics())
            .or_else(|| {
                runmat_builtins::builtin_function_by_name(call_name)
                    .map(|builtin| builtin.semantics())
            })
            .or_else(|| runmat_builtins::builtin_semantics_for_name(call_name))
        else {
            return Ok(None);
        };
        if !matches!(
            semantics.workspace_effect,
            Some(
                runmat_builtins::BuiltinWorkspaceEffect::LoadsExternalBindings
                    | runmat_builtins::BuiltinWorkspaceEffect::DynamicEvalCurrentWorkspace
            )
        ) {
            return Ok(None);
        }

        Ok(self
            .plain_call_builtin_workspace_effect(call_name, span, lexical_bindings_apply)?
            .filter(|effect| {
                matches!(
                    effect,
                    runmat_builtins::BuiltinWorkspaceEffect::LoadsExternalBindings
                        | runmat_builtins::BuiltinWorkspaceEffect::DynamicEvalCurrentWorkspace
                )
            }))
    }

    fn lower_statement_value_expr(
        &mut self,
        expr: &AstExpr,
        requested_outputs: RequestedOutputCount,
    ) -> Result<HirExpr, HirError> {
        let exposes_current_workspace = matches!(
            self.stmt_expr_call_exposes_external_bindings(expr)?,
            Some(runmat_builtins::BuiltinWorkspaceEffect::DynamicEvalCurrentWorkspace)
        );
        let lowered = self.lower_expr_semantic_requested(expr, requested_outputs)?;
        if exposes_current_workspace {
            self.mark_external_bindings_visible();
        }
        Ok(lowered)
    }

    fn plain_call_builtin_workspace_effect(
        &self,
        name: &str,
        span: Span,
        lexical_bindings_apply: bool,
    ) -> Result<Option<runmat_builtins::BuiltinWorkspaceEffect>, HirError> {
        if lexical_bindings_apply && self.lookup_binding(name).is_some() {
            return Ok(None);
        }
        if self
            .resolve_imported_constructor_target(name, span)?
            .is_some()
            || self.class_id_for_name(name).is_some()
            || self.resolve_scoped_function_name(name).is_some()
            || self.external_function(name).is_some()
        {
            return Ok(None);
        }
        if self.explicit_import_call_target(name).is_some() {
            return Ok(None);
        }
        if let Some(semantics) = runmat_builtins::builtin_catalog_entry_by_name(name)
            .map(|entry| entry.legacy_semantics())
            .or_else(|| {
                runmat_builtins::builtin_function_by_name(name).map(|builtin| builtin.semantics())
            })
            .or_else(|| runmat_builtins::builtin_semantics_for_name(name))
        {
            return Ok(semantics.workspace_effect);
        }
        if self.resolve_imported_call_target(name, span)?.is_some() {
            return Ok(None);
        }
        Ok(None)
    }

    fn requested_outputs_for_expr_stmt(
        &self,
        expr: &AstExpr,
    ) -> Result<RequestedOutputCount, HirError> {
        let name = match expr {
            AstExpr::FuncCall(name, _, _) | AstExpr::Ident(name, _) => name,
            _ => return Ok(RequestedOutputCount::One),
        };
        if self.lookup_binding(name).is_none() {
            // Plain calls resolve constructors before scoped functions and builtins.
            // A constructor's object result remains observed even when its name
            // collides with a catalogued no-auto-output builtin.
            // An ambiguous wildcard import is not a constructor here: the
            // expression lowering reports it for a call (`C()`), and a bare
            // name (`C;`) is left to ordinary variable resolution.
            if matches!(
                self.resolve_imported_constructor_target(name, expr.span()),
                Ok(Some(_))
            ) || self.class_id_for_name(name).is_some()
            {
                return Ok(RequestedOutputCount::One);
            }
            if let Some(function) = self.resolve_scoped_function_name(name) {
                return Ok(
                    if self
                        .local_function_output_arities
                        .get(&function)
                        .copied()
                        .is_some_and(FunctionOutputArity::is_declared_zero_output)
                    {
                        RequestedOutputCount::Zero
                    } else {
                        RequestedOutputCount::One
                    },
                );
            }
            if let Some(function) = self.external_function(name).copied() {
                return Ok(
                    if self
                        .external_function_output_arities
                        .get(&function)
                        .copied()
                        .is_some_and(FunctionOutputArity::is_declared_zero_output)
                    {
                        RequestedOutputCount::Zero
                    } else {
                        RequestedOutputCount::One
                    },
                );
            }
            // MATLAB's `buildtool` returns no outputs. A bare statement that
            // no binding, local function or path function claims is the
            // zero-word command; a late workspace variable still wins at run
            // time through the workspace-first lookup.
            if name == BUILD_TOOL_NAME {
                return Ok(RequestedOutputCount::Zero);
            }
            // A catalogued no-auto-output call is an unobserved statement
            // invocation. Its own explicit console effect (if any) is still
            // executed even when the source statement has a semicolon.
            if runmat_builtins::builtin_declares_zero_outputs(name)
                || runmat_builtins::suppresses_auto_output(name)
            {
                return Ok(RequestedOutputCount::Zero);
            }
        }
        Ok(RequestedOutputCount::One)
    }

    fn binding_call_expr_kind(
        &mut self,
        binding: BindingId,
        args: Vec<HirExpr>,
        requested_outputs: RequestedOutputCount,
        indexing_context: runmat_types::ObjectIndexingContext,
        span: Span,
        force_dynamic_call_dispatch: bool,
    ) -> HirExprKind {
        let base = HirExpr {
            id: self.alloc_expr_id(),
            kind: HirExprKind::Binding(binding),
            span,
        };
        let needs_dynamic_call_dispatch = args.iter().any(HirExpr::expands_call_argument_sequence);
        if force_dynamic_call_dispatch {
            // Explicit name=value syntax selects a call, unlike ordinary
            // parentheses whose bound receiver may be an array or callable.
            HirExprKind::Call(HirCall {
                callee: HirCallableRef::DynamicExpr(Box::new(base)),
                args,
                authored_arguments: None,
                syntax: CallSyntax::Plain,
                requested_outputs,
                workspace_first_name: None,
                bare_identifier: false,
            })
        } else if !needs_dynamic_call_dispatch
            && requested_outputs.known_count() == Some(1)
            && indexing_context != runmat_types::ObjectIndexingContext::Statement
        {
            HirExprKind::Index(
                Box::new(base),
                IndexingSemantics {
                    kind: IndexKind::Paren,
                    components: args.into_iter().map(IndexComponent::Expr).collect(),
                    result_context: IndexResultContext::ReadSingle,
                },
            )
        } else {
            // The bound value may be an array or a callable. A requested
            // sequence count does not establish which one it is: the shared
            // subscript protocol selects indexing versus invocation from the
            // actual receiver and carries the destination's output count.
            HirExprKind::SubscriptChain(crate::HirSubscriptChain {
                root: Box::new(base),
                steps: vec![crate::HirSubscriptStep::Index(IndexingSemantics {
                    kind: IndexKind::Paren,
                    components: args
                        .into_iter()
                        .map(|arg| match &arg.kind {
                            HirExprKind::Colon => IndexComponent::Colon,
                            HirExprKind::End => IndexComponent::End {
                                dim: None,
                                offset: 0,
                            },
                            _ => IndexComponent::Expr(arg),
                        })
                        .collect(),
                    result_context: IndexResultContext::ReadSingle,
                })],
                sequence_use: runmat_types::SequenceUse::from_requested_outputs(requested_outputs),
                context: indexing_context,
            })
        }
    }

    fn seed_existing_workspace_bindings(
        &mut self,
        variables: &dyn crate::WorkspaceBindingView,
        owner: FunctionId,
    ) {
        variables.visit_in_slot_order(&mut |name, _| {
            if self.current_scope().bindings.contains_key(name) {
                return;
            }
            let id = self.alloc_binding_id();
            self.current_scope_mut()
                .bindings
                .insert(name.to_owned(), id);
            self.assembly.bindings.push(HirBinding {
                id,
                owner: BindingOwner::Function(owner),
                name: BindingName(name.to_owned()),
                role: BindingRole::IncomingWorkspace,
                storage: BindingStorage::Lexical,
                workspace_visibility: WorkspaceVisibility::TopLevel,
                declared_span: Span { start: 0, end: 0 },
            });
        });
    }

    fn binding_for_write(&mut self, name: &str, span: Span) -> BindingId {
        if let Some(binding) = self.lookup_binding(name) {
            self.record_capture_if_outer(binding);
            binding
        } else {
            self.define_binding(name, BindingRole::Local, BindingStorage::Lexical, span)
        }
    }

    fn record_capture_if_outer(&mut self, binding: BindingId) {
        let BindingOwner::Function(current) = self.current_scope().owner else {
            return;
        };
        let owner = self
            .assembly
            .bindings
            .iter()
            .find(|candidate| candidate.id == binding)
            .and_then(|candidate| match candidate.owner {
                BindingOwner::Function(owner) => Some(owner),
                _ => None,
            });
        if let Some(owner) = owner {
            if owner != current {
                if let Some(owner_index) = self
                    .scopes
                    .iter()
                    .position(|scope| scope.owner == BindingOwner::Function(owner))
                {
                    let functions = self
                        .scopes
                        .iter()
                        .skip(owner_index + 1)
                        .filter_map(|scope| match scope.owner {
                            BindingOwner::Function(owner) => Some(owner),
                            BindingOwner::Module(_) => None,
                        })
                        .collect::<Vec<_>>();
                    for function in functions {
                        self.record_capture(function, binding, owner);
                    }
                } else {
                    self.record_capture(current, binding, owner);
                }
            }
        }
    }

    fn record_capture(&mut self, function: FunctionId, binding: BindingId, owner: FunctionId) {
        let captures = self.captures.entry(function).or_default();
        if !captures
            .iter()
            .any(|capture| capture.binding == binding && capture.from_function == owner)
        {
            captures.push(CapturedBinding {
                binding,
                from_function: owner,
            });
        }
    }

    fn lookup_binding(&self, name: &str) -> Option<BindingId> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.bindings.get(name).copied())
    }

    fn binding_ids_for_owner(&self, owner: FunctionId) -> Vec<BindingId> {
        self.assembly
            .bindings
            .iter()
            .filter_map(|binding| match binding.owner {
                BindingOwner::Function(id) if id == owner => Some(binding.id),
                _ => None,
            })
            .collect()
    }

    fn lower_function(&mut self, spec: LowerFunctionSpec<'_>) -> Result<HirFunction, HirError> {
        self.lower_function_with_entry(spec, Vec::new())
    }

    fn lower_function_with_entry(
        &mut self,
        spec: LowerFunctionSpec<'_>,
        checks: Vec<AstStmt>,
    ) -> Result<HirFunction, HirError> {
        let LowerFunctionSpec {
            id,
            name,
            inputs,
            outputs,
            body,
            span,
            kind,
            modifiers,
            parent,
            enclosing_class,
        } = spec;
        let mut plan = arguments::plan(inputs, outputs, span)?;
        plan.entry.extend(checks);
        let inputs = &plan.inputs;
        let mut imports = Vec::new();
        collect_scope_imports(body, &mut imports);
        validate_semantic_imports(&imports)?;
        self.hir_index.imports.extend(
            imports
                .iter()
                .cloned()
                .map(|import| ImportResolution { import }),
        );
        // A function's whole body can use its imports. Only a lexically
        // nested function inherits the enclosing function's import list.
        if let Some(outer) = parent.and(self.function_import_scopes.last()) {
            let inherited = outer
                .iter()
                .filter(|candidate| {
                    !imports
                        .iter()
                        .any(|local| match (candidate.wildcard, local.wildcard) {
                            (true, true) => candidate.path == local.path,
                            (false, false) => candidate.path.0.last() == local.path.0.last(),
                            _ => false,
                        })
                })
                .cloned()
                .collect::<Vec<_>>();
            imports.extend(inherited);
        }
        let active_class_method = if matches!(&kind, FunctionKind::ClassMethod { .. }) {
            let class = enclosing_class
                .and_then(|class| self.class_identities.get(&class))
                .cloned()
                .ok_or_else(|| HirError::new("class method lacks its declared class identity"))?;
            let receiver = match (&kind, outputs) {
                (
                    FunctionKind::ClassMethod {
                        role: runmat_types::ClassMethodRole::Constructor,
                        ..
                    },
                    [output],
                ) => Some(output.clone()),
                _ => None,
            };
            Some((id, class, receiver))
        } else {
            None
        };
        let prior_class_method =
            std::mem::replace(&mut self.active_class_method, active_class_method);
        self.function_import_scopes.push(imports);
        let result = self.with_private_alias_scope_for_function(name, |ctx| {
            ctx.local_function_name_scopes.push(HashMap::new());
            let result = ctx.with_scope(
                id,
                WorkspaceVisibility::Hidden,
                modifiers.clone(),
                false,
                |ctx| {
                    for stmt in body {
                        if let AstStmt::Function { name, outputs, .. } = stmt {
                            ctx.reserve_local_function_name_with_outputs(name, outputs);
                        }
                    }
                    let function_inputs =
                        function_inputs::LoweredFunctionInputs::resolve(id, inputs, |param| {
                            ctx.define_binding(
                                param,
                                BindingRole::Parameter,
                                BindingStorage::Lexical,
                                span,
                            )
                        })?;
                    let function_inputs::LoweredInputAbi {
                        bindings: param_ids,
                        varargin,
                        ordered,
                    } = function_inputs.into_abi()?;
                    let mut output_ids = Vec::new();
                    for output in outputs {
                        output_ids.push(ctx.lookup_binding(output).unwrap_or_else(|| {
                            ctx.define_binding(
                                output,
                                BindingRole::Output,
                                BindingStorage::Lexical,
                                span,
                            )
                        }));
                    }
                    let implicit_nargin = Some(ctx.define_binding(
                        "nargin",
                        BindingRole::Local,
                        BindingStorage::Lexical,
                        span,
                    ));
                    let implicit_nargout = Some(ctx.define_binding(
                        "nargout",
                        BindingRole::Local,
                        BindingStorage::Lexical,
                        span,
                    ));
                    let mut argument_validations_hir = Vec::new();
                    for block in &inputs.argument_blocks {
                        if !matches!(
                            &block.kind,
                            runmat_parser::FunctionArgumentsBlockKind::Input
                        ) {
                            return Err(HirError::new("unsupported function arguments-block kind")
                                .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED)
                                .with_span(span));
                        }
                    }
                    let mut seen_argument_validation_bindings = HashSet::new();
                    for decl in inputs.named_argument_validations() {
                        if decl.has_unsupported_trailing {
                            return Err(HirError::new(
                                "unsupported arguments-block validator syntax",
                            )
                            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNSUPPORTED)
                            .with_span(span));
                        }
                        let Some(binding) = ctx.lookup_binding(&decl.name) else {
                            return Err(HirError::new(format!(
                                "arguments block declaration '{}' does not match a function input",
                                decl.name
                            ))
                            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN)
                            .with_span(span));
                        };
                        if !param_ids.contains(&binding) {
                            return Err(HirError::new(format!(
                            "arguments block declaration '{}' must reference an input parameter",
                            decl.name
                        ))
                            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN)
                            .with_span(span));
                        }
                        if !seen_argument_validation_bindings.insert(binding) {
                            return Err(HirError::new(format!(
                                "arguments block declaration '{}' appears more than once",
                                decl.name
                            ))
                            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_DUPLICATE)
                            .with_span(span));
                        }
                        let default_value = match &decl.default_value {
                            None => None,
                            Some(expr) => Some(Self::lower_function_argument_default(expr, span)?),
                        };
                        let mut parser_validators = decl.validators.clone();
                        let mut class_name = decl.class_name.clone();
                        if parser_validators.is_empty() {
                            if let Some(name) = decl.class_name.as_deref() {
                                if Self::is_builtin_function_argument_validator(name) {
                                    class_name = None;
                                    parser_validators.push(
                                        runmat_parser::FunctionArgValidatorDecl {
                                            name: name.into(),
                                            args: Vec::new(),
                                        },
                                    );
                                }
                            }
                        }
                        let mut validators = Vec::with_capacity(parser_validators.len());
                        for validator in &parser_validators {
                            validators
                                .push(Self::lower_function_argument_validator(validator, span)?);
                        }
                        argument_validations_hir.push(FunctionArgumentValidation {
                            binding,
                            size: decl.size.as_ref().map(|size| FunctionArgSizeSpec {
                                rows: match size.rows {
                                    runmat_parser::FunctionArgDim::Any => FunctionArgDim::Any,
                                    runmat_parser::FunctionArgDim::Exact(value) => {
                                        FunctionArgDim::Exact(value)
                                    }
                                },
                                cols: match size.cols {
                                    runmat_parser::FunctionArgDim::Any => FunctionArgDim::Any,
                                    runmat_parser::FunctionArgDim::Exact(value) => {
                                        FunctionArgDim::Exact(value)
                                    }
                                },
                            }),
                            class_name,
                            validators,
                            default_value,
                        });
                    }
                    let previous = std::mem::replace(&mut ctx.output_checks, plan.exit);
                    let statements = plan.entry.iter().chain(body).collect::<Vec<_>>();
                    let result = ctx.lower_stmt_refs(&statements);
                    let exit = std::mem::replace(&mut ctx.output_checks, previous);
                    let mut hir_body = result?;
                    hir_body
                        .statements
                        .extend(ctx.lower_stmts_semantic(&exit)?.statements);
                    for stmt in body {
                        if let AstStmt::Function {
                            name,
                            inputs,
                            outputs,
                            body,
                            isolated,
                            is_async,
                            span,
                        } = stmt
                        {
                            let nested_id = ctx
                                .local_function_id_in_current_scope(name)
                                .ok_or_else(|| {
                                    HirError::new(format!(
                                        "internal error: missing nested function id for '{name}'"
                                    ))
                                    .with_span(*span)
                                })?;
                            let nested = ctx.lower_function(LowerFunctionSpec {
                                id: nested_id,
                                name,
                                inputs,
                                outputs,
                                body,
                                span: *span,
                                kind: FunctionKind::Named,
                                modifiers: FunctionModifiers {
                                    isolated: *isolated,
                                    is_async: *is_async,
                                },
                                parent: Some(id),
                                enclosing_class,
                            })?;
                            ctx.assembly.functions.push(nested);
                        }
                    }
                    let locals = ctx.binding_ids_for_owner(id);
                    let captures = ctx.captures.remove(&id).unwrap_or_default();
                    if modifiers.isolated && !captures.is_empty() {
                        return Err(HirError::new(
                            "isolated functions cannot capture outer lexical bindings",
                        )
                        .with_identifier(IDENT_ISOLATED_LEXICAL_CAPTURE_UNSUPPORTED)
                        .with_span(span));
                    }
                    ctx.hir_index.functions.push(FunctionResolution {
                        name: FunctionName(name.to_string()),
                        function: id,
                        parent,
                        span,
                    });
                    Ok(HirFunction {
                        imports: ctx.scoped_imports().to_vec(),
                        source_text: None,
                        id,
                        module: ctx.module,
                        parent,
                        enclosing_class,
                        name: FunctionName(name.to_string()),
                        kind,
                        params: param_ids.clone(),
                        outputs: output_ids.clone(),
                        abi: FunctionAbi {
                            fixed_inputs: param_ids,
                            varargin,
                            fixed_outputs: output_ids,
                            varargout: outputs
                                .last()
                                .filter(|p| p.as_str() == "varargout")
                                .and_then(|p| ctx.lookup_binding(p)),
                            implicit_nargin,
                            implicit_nargout,
                            ordered_inputs: ordered,
                        },
                        argument_validations: argument_validations_hir,
                        locals,
                        captures,
                        modifiers,
                        body: hir_body,
                        span,
                    })
                },
            );
            ctx.local_function_name_scopes.pop();
            result
        });
        self.function_import_scopes.pop();
        self.active_class_method = prior_class_method;
        result
    }

    fn scoped_imports(&self) -> &[HirImport] {
        self.function_import_scopes.last().map_or(
            self.assembly.modules[self.module.0].imports.as_slice(),
            Vec::as_slice,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_class(
        &mut self,
        class_attributes: &[runmat_parser::Attr],
        name: &str,
        super_class: Option<&str>,
        direct_superclasses: Option<&runmat_parser::ClassParentSyntax>,
        members: &[runmat_parser::ClassMember],
        linked: Option<&FolderMethods<'_>>,
        span: Span,
    ) -> Result<HirClass, HirError> {
        if super_class.is_some_and(|sup| sup == name)
            || direct_superclasses
                .is_some_and(|parents| parents.names.iter().any(|parent| parent == name))
        {
            return Err(
                HirError::new(format!("Class '{name}' cannot inherit from itself"))
                    .with_identifier(IDENT_CLASS_SELF_INHERITANCE_INVALID),
            );
        }
        if super_class.is_some() && direct_superclasses.is_some() {
            return Err(
                HirError::new("class has competing superclass declarations").with_span(span)
            );
        }
        let class_id = self.reserve_class_name(name);
        let class_identity = ClassIdentity::new(name.to_string())
            .map_err(|error| HirError::new(error.to_string()).with_span(span))?;
        self.class_identities.insert(class_id, class_identity);
        self.assembly.modules[self.module.0].classes.push(class_id);
        let mut properties = Vec::new();
        let mut property_defaults = Vec::new();
        let mut methods = Vec::new();
        let mut events = Vec::new();
        let mut enumerations = Vec::new();
        let mut arguments = Vec::new();
        let mut property_names = HashSet::new();
        let mut method_names = HashSet::new();
        let mut event_names = HashSet::new();
        let is_sealed = class_attributes
            .iter()
            .any(|attr| attr.name.eq_ignore_ascii_case("Sealed"));
        let is_abstract = class_attributes
            .iter()
            .any(|attr| attr.name.eq_ignore_ascii_case("Abstract"));

        let builtin_super_class = super_class
            .filter(|super_name| self.external_class_declaration(super_name).is_some())
            .map(ToOwned::to_owned);

        let resolve_super = |super_name: &str| {
            if self.external_class_declaration(super_name).is_some() {
                None
            } else {
                self.class_names.get(super_name).copied().or_else(|| {
                    self.assembly
                        .classes
                        .iter()
                        .find(|candidate| {
                            candidate.declaration.name.0.len() == 1
                                && candidate.declaration.name.0[0].0 == super_name
                        })
                        .map(|candidate| candidate.declaration.id)
                })
            }
        };
        let resolved_super = super_class.and_then(&resolve_super);
        let typed_direct = direct_superclasses
            .map(|parents| {
                let names = parents
                    .names
                    .iter()
                    .map(|raw| {
                        if let Some(known) =
                            resolve_super(raw).and_then(|id| self.class_identities.get(&id))
                        {
                            return Ok(known.clone());
                        }
                        ClassIdentity::new(raw.clone())
                            .map_err(|error| HirError::new(error.to_string()).with_span(span))
                    })
                    .collect::<Result<Vec<_>, HirError>>()?;
                if names.iter().collect::<HashSet<_>>().len() != names.len() {
                    return Err(HirError::new("class repeats a direct superclass").with_span(span));
                }
                Ok::<_, HirError>(runmat_types::DirectSuperclassDeclaration {
                    names,
                    handle_compatible: parents.handle_compatible,
                })
            })
            .transpose()?;

        let is_handle_parent = |name: &str| {
            self.external_class_declaration(name)
                .is_some_and(|declaration| matches!(declaration.kind, ClassKind::Handle))
                || resolve_super(name)
                    .and_then(|id| {
                        self.assembly
                            .classes
                            .iter()
                            .find(|class| class.declaration.id == id)
                    })
                    .is_some_and(|class| matches!(class.declaration.kind, ClassKind::Handle))
        };
        let kind = if super_class.is_some_and(&is_handle_parent)
            || direct_superclasses
                .is_some_and(|parents| parents.names.iter().any(|name| is_handle_parent(name)))
        {
            ClassKind::Handle
        } else {
            ClassKind::Value
        };

        let mut validated =
            arguments::property_setters(members, matches!(kind, ClassKind::Handle))?;
        let implicit_group = runmat_parser::ClassMember::Methods {
            attributes: Vec::new(),
            body: Vec::new(),
            span,
        };
        let extra = linked
            .filter(|files| !files.implicit.is_empty())
            .map(|files| (&implicit_group, files.implicit.as_slice()));
        for (member, extra_files) in members
            .iter()
            .chain(&validated.implicit)
            .map(|member| (member, &[][..]))
            .chain(extra)
        {
            match member {
                runmat_parser::ClassMember::Properties {
                    attributes, names, ..
                } => {
                    let declared_attributes = semantic_attributes(attributes);
                    let attributes = property_attributes(name, attributes)?;
                    for property_decl in names {
                        let prop_name = &property_decl.name;
                        if !property_names.insert(prop_name.clone()) {
                            return Err(HirError::new(format!(
                                "Duplicate property '{prop_name}' in class {name}"
                            ))
                            .with_identifier(IDENT_CLASS_MEMBER_DUPLICATE));
                        }
                        if method_names.contains(prop_name) || event_names.contains(prop_name) {
                            return Err(HirError::new(format!(
                                "Name '{prop_name}' conflicts with another member in class {name}"
                            ))
                            .with_identifier(IDENT_CLASS_MEMBER_NAME_CONFLICT));
                        }
                        // An unconstrained date or duration property starts with a
                        // typed 0-by-0 array. Never run a setter to initialize it.
                        let implicit = property_decl
                            .validation
                            .as_ref()
                            .filter(|v| {
                                v.size.is_none()
                                    && !attributes.is_dependent
                                    && !attributes.is_constant
                            })
                            .and_then(|v| v.class_name.as_deref())
                            .filter(|name| matches!(*name, "datetime" | "duration"))
                            .map(|name| {
                                AstExpr::FuncCall(
                                    format!("{name}.empty"),
                                    vec![],
                                    property_decl.span,
                                )
                            });
                        let default = property_decl
                            .default
                            .as_ref()
                            .or(implicit.as_ref())
                            .map(|expr| self.lower_class_default(expr))
                            .transpose()?;
                        let property_name = crate::MemberName(prop_name.clone());
                        if let Some(value) = default {
                            property_defaults.push(ClassPropertyDefault {
                                property: property_name.clone(),
                                value,
                            });
                        }
                        properties.push(PropertyDeclaration {
                            name: property_name,
                            attributes: attributes.clone(),
                            declared_attributes: declared_attributes.clone(),
                            has_default: property_decl.default.is_some() || implicit.is_some(),
                            span: property_decl.span,
                        });
                    }
                }
                runmat_parser::ClassMember::Methods {
                    attributes, body, ..
                } => {
                    let declared_attributes = semantic_attributes(attributes);
                    let is_static = attributes
                        .iter()
                        .any(|attr| attr.name.eq_ignore_ascii_case("Static"));
                    let method_attributes = method_attributes(name, attributes)?;
                    let declared = body.iter().map(|stmt| {
                        let separate = linked
                            .and_then(|table| table.declared.get(&stmt.span()))
                            .copied();
                        (stmt, separate)
                    });
                    for (stmt, separate) in
                        declared.chain(extra_files.iter().map(|&file| (file.0, Some(file))))
                    {
                        let (implementation, module) = separate.unwrap_or((stmt, self.module));
                        if let AstStmt::Function {
                            name: method_name,
                            inputs,
                            outputs,
                            body,
                            isolated,
                            is_async,
                            span,
                        } = implementation
                        {
                            let method_name = if separate.is_some() {
                                method_name
                                    .rsplit('.')
                                    .next()
                                    .unwrap_or(method_name)
                                    .to_owned()
                            } else {
                                method_name.clone()
                            };
                            let method_name = &method_name;
                            let function_id = self.take_function_id();
                            let qualified_method_name = format!("{name}.{method_name}");
                            let checks =
                                validated.prologues.remove(method_name).unwrap_or_default();
                            let class_module = self.module;
                            self.module = module;
                            let function = self.lower_function_with_entry(
                                LowerFunctionSpec {
                                    id: function_id,
                                    name: &qualified_method_name,
                                    inputs,
                                    outputs,
                                    body,
                                    span: *span,
                                    kind: FunctionKind::ClassMethod {
                                        is_static,
                                        role: class_method_role(name, method_name, is_static),
                                    },
                                    modifiers: FunctionModifiers {
                                        isolated: *isolated,
                                        is_async: *is_async,
                                    },
                                    parent: None,
                                    enclosing_class: Some(class_id),
                                },
                                checks,
                            )?;
                            self.module = class_module;
                            self.assembly.functions.push(function);
                            if !method_names.insert(method_name.clone()) {
                                return Err(HirError::new(format!(
                                    "Duplicate method '{method_name}' in class {name}",
                                ))
                                .with_identifier(IDENT_CLASS_MEMBER_DUPLICATE));
                            }
                            if property_names.contains(method_name)
                                || event_names.contains(method_name)
                            {
                                return Err(HirError::new(format!(
                                    "Name '{method_name}' conflicts with another member in class {name}",
                                ))
                                .with_identifier(IDENT_CLASS_MEMBER_NAME_CONFLICT));
                            }
                            methods.push(MethodDeclaration {
                                implementation_source: separate
                                    .map(|_| self.assembly.modules[module.0].source_id),
                                function: function_id,
                                name: crate::MethodName(method_name.clone()),
                                is_static,
                                role: class_method_role(name, method_name, is_static),
                                attributes: method_attributes.clone(),
                                declared_attributes: declared_attributes.clone(),
                                span: *span,
                            });
                        }
                    }
                }
                runmat_parser::ClassMember::Events {
                    attributes, names, ..
                } => {
                    let declared_attributes = semantic_attributes(attributes);
                    let event_attributes = event_attributes(name, attributes)?;
                    for event in names {
                        if event.name == name {
                            return Err(HirError::new(format!(
                                "event '{}' cannot have the same name as its class",
                                event.name
                            ))
                            .with_identifier(IDENT_CLASS_MEMBER_NAME_CONFLICT));
                        }
                        if !event_names.insert(event.name.clone()) {
                            return Err(HirError::new(format!(
                                "Duplicate event '{}' in class {name}",
                                event.name
                            ))
                            .with_identifier(IDENT_CLASS_MEMBER_DUPLICATE));
                        }
                        if property_names.contains(&event.name)
                            || method_names.contains(&event.name)
                        {
                            return Err(HirError::new(format!(
                                "Name '{}' used for event conflicts with existing member in class {name}",
                                event.name
                            ))
                            .with_identifier(IDENT_CLASS_MEMBER_NAME_CONFLICT));
                        }
                        events.push(EventDeclaration {
                            name: crate::MemberName(event.name.clone()),
                            attributes: event_attributes.clone(),
                            declared_attributes: declared_attributes.clone(),
                            span: event.span,
                        });
                    }
                }
                runmat_parser::ClassMember::Enumeration {
                    attributes, names, ..
                } => {
                    let declared_attributes = semantic_attributes(attributes);
                    let mut seen = HashSet::new();
                    for enumeration in names {
                        if !seen.insert(&enumeration.name) {
                            return Err(HirError::new(format!(
                                "Duplicate enumeration '{}' in class {name}",
                                enumeration.name
                            ))
                            .with_identifier(IDENT_CLASS_MEMBER_DUPLICATE));
                        }
                        if property_names.contains(&enumeration.name)
                            || method_names.contains(&enumeration.name)
                        {
                            return Err(HirError::new(format!(
                                "Name '{}' used for enumeration conflicts with existing member in class {name}",
                                enumeration.name
                            ))
                            .with_identifier(IDENT_CLASS_MEMBER_NAME_CONFLICT));
                        }
                        let numeric_initializer = match enumeration.arguments.as_slice() {
                            [] => None,
                            [arg] => {
                                let literal = match arg {
                                    AstExpr::Number(n, _) => n.parse::<f64>().ok(),
                                    AstExpr::Unary(sign @ (UnOp::Minus | UnOp::Plus), inner, _) => {
                                        match inner.as_ref() {
                                            AstExpr::Number(n, _) => {
                                                n.parse::<f64>().ok().map(|v| {
                                                    if matches!(sign, UnOp::Minus) {
                                                        -v
                                                    } else {
                                                        v
                                                    }
                                                })
                                            }
                                            _ => None,
                                        }
                                    }
                                    _ => None,
                                };
                                Some(
                                    literal
                                        .filter(|n| n.is_finite())
                                        .ok_or_else(|| {
                                            HirError::new(
                                                "Expected a finite numeric enumeration initializer",
                                            )
                                            .with_span(arg.span())
                                        })?
                                        .to_bits(),
                                )
                            }
                            _ => {
                                return Err(HirError::new(
                                    "Expected one numeric enumeration initializer",
                                )
                                .with_span(enumeration.span))
                            }
                        };
                        enumerations.push(EnumerationDeclaration {
                            numeric_initializer,
                            name: crate::MemberName(enumeration.name.clone()),
                            declared_attributes: declared_attributes.clone(),
                            span: enumeration.span,
                        });
                    }
                }
                runmat_parser::ClassMember::Arguments {
                    attributes, span, ..
                } => {
                    arguments.push(ClassArgumentBlock {
                        declared_attributes: semantic_attributes(attributes),
                        span: *span,
                    });
                }
            }
        }

        let qualified = QualifiedName(vec![SymbolName(name.to_string())]);
        self.hir_index.classes.push(ClassResolution {
            name: qualified.clone(),
            class: class_id,
            span,
        });

        if !events.is_empty() && !matches!(kind, ClassKind::Handle) {
            return Err(HirError::new(format!(
                "class '{name}' must inherit from handle to declare events"
            ))
            .with_identifier(IDENT_CLASS_EVENT_ATTRIBUTE_INVALID));
        }

        Ok(HirClass {
            module: self.module,
            declaration: ClassDeclaration {
                id: class_id,
                source: self.assembly.modules[self.module.0].source_id,
                name: qualified,
                inheritance: InheritanceDeclaration {
                    declared_super_class: super_class.map(ToOwned::to_owned),
                    resolved_super_class: resolved_super,
                    builtin_super_class,
                    direct_superclasses: typed_direct,
                },
                kind,
                is_sealed,
                is_abstract,
                declared_attributes: semantic_attributes(class_attributes),
                properties,
                methods,
                events,
                enumerations,
                span,
            },
            property_defaults,
            arguments,
        })
    }

    fn lower_function_argument_default(
        expr: &AstExpr,
        span: Span,
    ) -> Result<FunctionArgDefaultValue, HirError> {
        match expr {
            AstExpr::IntegerLiteral(value, _) => {
                Ok(FunctionArgDefaultValue::Integer(value.clone()))
            }
            AstExpr::Number(_, _) | AstExpr::Unary(UnOp::Plus, _, _) | AstExpr::Unary(UnOp::Minus, _, _) => {
                let parsed = Self::lower_validator_numeric_literal_expr(expr).ok_or_else(|| {
                    HirError::new("arguments default value must be a numeric literal")
                        .with_identifier(IDENT_FUNCTION_ARGUMENT_DEFAULT_UNSUPPORTED)
                        .with_span(span)
                })?;
                Ok(FunctionArgDefaultValue::Number(parsed))
            }
            AstExpr::String(value, _) => {
                let unquoted = value
                    .strip_prefix('"')
                    .and_then(|rest| rest.strip_suffix('"'))
                    .or_else(|| value.strip_prefix('\'').and_then(|rest| rest.strip_suffix('\'')))
                    .unwrap_or(value)
                    .to_string();
                Ok(FunctionArgDefaultValue::String(unquoted))
            }
            AstExpr::Ident(name, _) if name.eq_ignore_ascii_case("true") => {
                Ok(FunctionArgDefaultValue::Bool(true))
            }
            AstExpr::Ident(name, _) if name.eq_ignore_ascii_case("false") => {
                Ok(FunctionArgDefaultValue::Bool(false))
            }
            AstExpr::Tensor(rows, _) if rows.is_empty() || rows.iter().all(Vec::is_empty) => {
                Ok(FunctionArgDefaultValue::EmptyArray)
            }
            _ => Err(HirError::new(
                "unsupported arguments default value; expected literal number, string, true, false, or []",
            )
            .with_identifier(IDENT_FUNCTION_ARGUMENT_DEFAULT_UNSUPPORTED)
            .with_span(span)),
        }
    }

    fn lower_function_argument_validator(
        validator: &runmat_parser::FunctionArgValidatorDecl,
        span: Span,
    ) -> Result<FunctionArgValidator, HirError> {
        match validator.name.as_str() {
            "mustBeA" => Ok(FunctionArgValidator::A(Self::lower_validator_text_list(
                &validator.args,
                span,
            )?)),
            "mustBeColumn" => Ok(FunctionArgValidator::Column),
            "mustBeFile" => Ok(FunctionArgValidator::File),
            "mustBeFinite" => Ok(FunctionArgValidator::Finite),
            "mustBeFloat" => Ok(FunctionArgValidator::Float),
            "mustBeFolder" => Ok(FunctionArgValidator::Folder),
            "mustBeNumericOrLogical" => Ok(FunctionArgValidator::NumericOrLogical),
            "mustBeNumeric" => Ok(FunctionArgValidator::Numeric),
            "mustBeText" => Ok(FunctionArgValidator::Text),
            "mustBeTextScalar" => Ok(FunctionArgValidator::TextScalar),
            "mustBeNonzeroLengthText" => Ok(FunctionArgValidator::NonzeroLengthText),
            "mustBeNonempty" => Ok(FunctionArgValidator::Nonempty),
            "mustBeScalarOrEmpty" => Ok(FunctionArgValidator::ScalarOrEmpty),
            "mustBeReal" => Ok(FunctionArgValidator::Real),
            "mustBeInteger" => Ok(FunctionArgValidator::Integer),
            "mustBeVector" => Ok(FunctionArgValidator::Vector {
                allow_all_empties: Self::lower_vector_allow_all_empties(&validator.args, span)?,
            }),
            "mustBePositive" => Ok(FunctionArgValidator::Positive),
            "mustBeNegative" => Ok(FunctionArgValidator::Negative),
            "mustBeNonnegative" => Ok(FunctionArgValidator::Nonnegative),
            "mustBeNonmissing" => Ok(FunctionArgValidator::Nonmissing),
            "mustBeNonNan" => Ok(FunctionArgValidator::NonNan),
            "mustBeNonzero" => Ok(FunctionArgValidator::Nonzero),
            "mustBeNonpositive" => Ok(FunctionArgValidator::Nonpositive),
            "mustBeNonsparse" => Ok(FunctionArgValidator::Nonsparse),
            "mustBeSparse" => Ok(FunctionArgValidator::Sparse),
            "mustBeValidVariableName" => Ok(FunctionArgValidator::ValidVariableName),
            "mustBeUnderlyingType" => Ok(FunctionArgValidator::UnderlyingType(
                Self::lower_validator_text_list(&validator.args, span)?,
            )),
            "mustBeMember" => Ok(FunctionArgValidator::Member(
                Self::lower_validator_literal_list(&validator.args, span)?,
            )),
            "mustBeInRange" => {
                let (lower, upper, inclusivity) =
                    Self::lower_validator_numeric_bounds(&validator.args, span)?;
                Ok(FunctionArgValidator::InRange(lower, upper, inclusivity))
            }
            "mustBeGreaterThanOrEqual" => {
                let threshold = Self::lower_validator_numeric_threshold(&validator.args, span)?;
                Ok(FunctionArgValidator::GreaterThanOrEqual(threshold))
            }
            "mustBeLessThanOrEqual" => {
                let threshold = Self::lower_validator_numeric_threshold(&validator.args, span)?;
                Ok(FunctionArgValidator::LessThanOrEqual(threshold))
            }
            "mustBeGreaterThan" => {
                let threshold = Self::lower_validator_numeric_threshold(&validator.args, span)?;
                Ok(FunctionArgValidator::GreaterThan(threshold))
            }
            "mustBeLessThan" => {
                let threshold = Self::lower_validator_numeric_threshold(&validator.args, span)?;
                Ok(FunctionArgValidator::LessThan(threshold))
            }
            _ => Err(HirError::new(format!(
                "unsupported arguments validator '{}'",
                validator.name
            ))
            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
            .with_span(span)),
        }
    }

    fn lower_validator_payload_arg(args: &[AstExpr], span: Span) -> Result<&AstExpr, HirError> {
        match args {
            [value] => Ok(value),
            [_, value] => Ok(value),
            _ => Err(
                HirError::new("validator requires one literal payload argument")
                    .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                    .with_span(span),
            ),
        }
    }

    fn lower_vector_allow_all_empties(args: &[AstExpr], span: Span) -> Result<bool, HirError> {
        match args {
            [] | [_] => Ok(false),
            [_, AstExpr::String(flag, _)]
                if Self::normalize_validator_string_literal(flag)
                    .eq_ignore_ascii_case("allow-all-empties") =>
            {
                Ok(true)
            }
            _ => Err(HirError::new(
                "mustBeVector accepts only the literal option 'allow-all-empties'",
            )
            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
            .with_span(span)),
        }
    }

    fn lower_validator_text_list(args: &[AstExpr], span: Span) -> Result<Vec<String>, HirError> {
        let payload = Self::lower_validator_payload_arg(args, span)?;
        let mut out = Vec::new();
        Self::collect_validator_text_literals(payload, &mut out)?;
        if out.is_empty() {
            return Err(HirError::new("validator text payload must not be empty")
                .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                .with_span(span));
        }
        Ok(out)
    }

    fn collect_validator_text_literals(
        expr: &AstExpr,
        out: &mut Vec<String>,
    ) -> Result<(), HirError> {
        match expr {
            AstExpr::String(value, _) => {
                out.push(Self::normalize_validator_string_literal(value));
                Ok(())
            }
            AstExpr::Tensor(rows, _) | AstExpr::Cell(rows, _) => {
                for row in rows {
                    for item in row {
                        Self::collect_validator_text_literals(item, out)?;
                    }
                }
                Ok(())
            }
            _ => Err(HirError::new(
                "validator text payload must be a string literal or literal string collection",
            )
            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
            .with_span(expr.span())),
        }
    }

    fn lower_validator_literal_list(
        args: &[AstExpr],
        span: Span,
    ) -> Result<Vec<FunctionArgValidationLiteral>, HirError> {
        let payload = Self::lower_validator_payload_arg(args, span)?;
        let mut out = Vec::new();
        Self::collect_validator_literals(payload, &mut out)?;
        if out.is_empty() {
            return Err(HirError::new("validator member payload must not be empty")
                .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                .with_span(span));
        }
        Ok(out)
    }

    fn collect_validator_literals(
        expr: &AstExpr,
        out: &mut Vec<FunctionArgValidationLiteral>,
    ) -> Result<(), HirError> {
        match expr {
            AstExpr::String(value, _) => {
                out.push(FunctionArgValidationLiteral::Text(
                    Self::normalize_validator_string_literal(value),
                ));
                Ok(())
            }
            AstExpr::Number(_, _) | AstExpr::Unary(_, _, _) => {
                let Some(value) = Self::lower_validator_numeric_literal_expr(expr) else {
                    return Err(HirError::new(
                        "validator member numeric payload must be a numeric literal",
                    )
                    .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                    .with_span(expr.span()));
                };
                out.push(FunctionArgValidationLiteral::Number(value));
                Ok(())
            }
            AstExpr::IntegerLiteral(value, _) => {
                out.push(FunctionArgValidationLiteral::Integer(value.clone()));
                Ok(())
            }
            AstExpr::Ident(name, _) if name == "true" => {
                out.push(FunctionArgValidationLiteral::Bool(true));
                Ok(())
            }
            AstExpr::Ident(name, _) if name == "false" => {
                out.push(FunctionArgValidationLiteral::Bool(false));
                Ok(())
            }
            AstExpr::Tensor(rows, _) | AstExpr::Cell(rows, _) => {
                for row in rows {
                    for item in row {
                        Self::collect_validator_literals(item, out)?;
                    }
                }
                Ok(())
            }
            _ => Err(HirError::new(
                "validator member payload must be a literal scalar or literal collection",
            )
            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
            .with_span(expr.span())),
        }
    }

    fn lower_validator_numeric_bounds(
        args: &[AstExpr],
        span: Span,
    ) -> Result<(f64, f64, FunctionArgRangeInclusivity), HirError> {
        let (lower_expr, upper_expr, flag_exprs): (&AstExpr, &AstExpr, &[AstExpr]) = match args {
            [lower, upper] => (lower, upper, &[]),
            [first, second, third] if Self::validator_arg_is_explicit_value(first) => {
                (second, third, &[])
            }
            [lower, upper, flag] => (lower, upper, std::slice::from_ref(flag)),
            [first, second, third, flag] if Self::validator_arg_is_explicit_value(first) => {
                (second, third, std::slice::from_ref(flag))
            }
            [lower, upper, _, _] => (lower, upper, &args[2..4]),
            [first, second, third, _, _] if Self::validator_arg_is_explicit_value(first) => {
                (second, third, &args[3..5])
            }
            _ => {
                return Err(
                    HirError::new("validator requires lower and upper numeric bounds")
                        .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                        .with_span(span),
                )
            }
        };
        let lower = Self::lower_validator_numeric_literal_expr(lower_expr).ok_or_else(|| {
            HirError::new("validator lower bound must be a numeric literal")
                .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                .with_span(span)
        })?;
        let upper = Self::lower_validator_numeric_literal_expr(upper_expr).ok_or_else(|| {
            HirError::new("validator upper bound must be a numeric literal")
                .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                .with_span(span)
        })?;
        let inclusivity = Self::lower_validator_range_inclusivity(flag_exprs, span)?;
        Ok((lower, upper, inclusivity))
    }

    fn validator_arg_is_explicit_value(expr: &AstExpr) -> bool {
        matches!(expr, AstExpr::Ident(_, _))
    }

    fn lower_validator_range_inclusivity(
        flags: &[AstExpr],
        span: Span,
    ) -> Result<FunctionArgRangeInclusivity, HirError> {
        match flags {
            [] => Ok(FunctionArgRangeInclusivity::CLOSED),
            [flag] => {
                let flag = Self::lower_validator_text_literal(flag)?;
                Self::lower_validator_single_range_flag(&flag, span)
            }
            [lower, upper] => {
                let lower = Self::lower_validator_bound_flag(
                    &Self::lower_validator_text_literal(lower)?,
                    span,
                )?;
                let upper = Self::lower_validator_bound_flag(
                    &Self::lower_validator_text_literal(upper)?,
                    span,
                )?;
                Ok(FunctionArgRangeInclusivity { lower, upper })
            }
            _ => Err(
                HirError::new("validator range accepts at most two inclusivity flags")
                    .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                    .with_span(span),
            ),
        }
    }

    fn lower_validator_text_literal(expr: &AstExpr) -> Result<String, HirError> {
        match expr {
            AstExpr::String(value, _) => Ok(Self::normalize_validator_string_literal(value)),
            _ => Err(
                HirError::new("validator range flag must be a string literal")
                    .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                    .with_span(expr.span()),
            ),
        }
    }

    fn lower_validator_single_range_flag(
        flag: &str,
        span: Span,
    ) -> Result<FunctionArgRangeInclusivity, HirError> {
        match flag.trim().to_ascii_lowercase().as_str() {
            "inclusive" => Ok(FunctionArgRangeInclusivity::CLOSED),
            "exclusive" => Ok(FunctionArgRangeInclusivity::OPEN),
            "exclude-lower" | "openleft" | "open-left" => Ok(FunctionArgRangeInclusivity::OPEN_LEFT),
            "exclude-upper" | "openright" | "open-right" => Ok(FunctionArgRangeInclusivity::OPEN_RIGHT),
            _ => Err(HirError::new(
                "validator range flag must be 'inclusive', 'exclusive', 'exclude-lower', or 'exclude-upper'",
            )
            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
            .with_span(span)),
        }
    }

    fn lower_validator_bound_flag(flag: &str, span: Span) -> Result<bool, HirError> {
        match flag.trim().to_ascii_lowercase().as_str() {
            "inclusive" => Ok(true),
            "exclusive" => Ok(false),
            _ => Err(HirError::new(
                "validator range bound flag must be 'inclusive' or 'exclusive'",
            )
            .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
            .with_span(span)),
        }
    }

    fn normalize_validator_string_literal(value: &str) -> String {
        if value.len() >= 2
            && ((value.starts_with('\'') && value.ends_with('\''))
                || (value.starts_with('"') && value.ends_with('"')))
        {
            value[1..value.len() - 1].to_string()
        } else {
            value.to_string()
        }
    }

    fn lower_validator_numeric_threshold(args: &[AstExpr], span: Span) -> Result<f64, HirError> {
        let threshold_expr = match args {
            [value] => value,
            [_, value] => value,
            _ => {
                return Err(
                    HirError::new("validator requires one numeric threshold argument")
                        .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                        .with_span(span),
                );
            }
        };
        Self::lower_validator_numeric_literal_expr(threshold_expr).ok_or_else(|| {
            HirError::new("validator threshold must be a numeric literal")
                .with_identifier(IDENT_FUNCTION_ARGUMENT_VALIDATION_UNKNOWN_VALIDATOR)
                .with_span(span)
        })
    }

    fn lower_validator_numeric_literal_expr(expr: &AstExpr) -> Option<f64> {
        match expr {
            AstExpr::Number(value, _) => value.parse::<f64>().ok(),
            AstExpr::Unary(UnOp::Plus, inner, _) => {
                Self::lower_validator_numeric_literal_expr(inner)
            }
            AstExpr::Unary(UnOp::Minus, inner, _) => {
                Self::lower_validator_numeric_literal_expr(inner).map(|value| -value)
            }
            _ => None,
        }
    }

    fn is_builtin_function_argument_validator(name: &str) -> bool {
        matches!(
            name,
            "mustBeFinite"
                | "mustBeA"
                | "mustBeColumn"
                | "mustBeFile"
                | "mustBeFloat"
                | "mustBeFolder"
                | "mustBeNumericOrLogical"
                | "mustBeNumeric"
                | "mustBeText"
                | "mustBeTextScalar"
                | "mustBeNonzeroLengthText"
                | "mustBeNonempty"
                | "mustBeScalarOrEmpty"
                | "mustBeReal"
                | "mustBeInteger"
                | "mustBeVector"
                | "mustBePositive"
                | "mustBeNegative"
                | "mustBeNonnegative"
                | "mustBeNonmissing"
                | "mustBeNonNan"
                | "mustBeNonzero"
                | "mustBeNonpositive"
                | "mustBeNonsparse"
                | "mustBeSparse"
                | "mustBeValidVariableName"
                | "mustBeUnderlyingType"
                | "mustBeMember"
                | "mustBeInRange"
                | "mustBeGreaterThanOrEqual"
                | "mustBeLessThanOrEqual"
                | "mustBeGreaterThan"
                | "mustBeLessThan"
        )
    }

    fn lower_stmt_refs(&mut self, stmts: &[&AstStmt]) -> Result<HirBlock, HirError> {
        let mut statements = Vec::new();
        for stmt in stmts {
            if matches!(stmt, AstStmt::Return(_)) && !self.output_checks.is_empty() {
                let checks = std::mem::take(&mut self.output_checks);
                let result = self.lower_stmts_semantic(&checks);
                self.output_checks = checks;
                statements.extend(result?.statements);
            }
            if let Some(stmt) = self.lower_stmt_hir(stmt)? {
                statements.push(stmt);
            }
        }
        Ok(HirBlock { statements })
    }

    fn lower_stmts_semantic(&mut self, stmts: &[AstStmt]) -> Result<HirBlock, HirError> {
        let refs: Vec<_> = stmts.iter().collect();
        self.lower_stmt_refs(&refs)
    }

    fn declare_syms_bindings(&mut self, args: &[AstExpr], allow_word_args: bool) {
        let mut saw_declared_symbol = false;
        for arg in args {
            let Some((text, span)) = syms_argument_text(arg, allow_word_args) else {
                continue;
            };
            for token in runmat_builtins::symbolic_declaration_tokens(&text) {
                if saw_declared_symbol && is_syms_assumption_keyword(token) {
                    continue;
                }
                if let Ok(declaration) = runmat_builtins::parse_symbolic_declaration(token) {
                    self.binding_for_write(&declaration.name, span);
                    for parameter in declaration.parameters {
                        self.binding_for_write(&parameter, span);
                    }
                    saw_declared_symbol = true;
                }
            }
        }
    }

    fn lower_stmt_hir(&mut self, stmt: &AstStmt) -> Result<Option<HirStmtNode>, HirError> {
        runmat_gc_api::safepoint_poll();
        let span = stmt.span();
        let kind = match stmt {
            AstStmt::ExprStmt(expr, suppressed, _) => {
                // A bare script uses the same caller workspace, path selection
                // and execution policy as run. Local bindings still win.
                let script_call;
                let expr = match expr {
                    AstExpr::Ident(name, _)
                        if self.project_scripts.contains(name)
                            && self.lookup_binding(name).is_none()
                            && self.resolve_scoped_function_name(name).is_none()
                            && self.external_function(name).is_none()
                            && self.explicit_import_call_target(name).is_none()
                            && self
                                .plain_call_builtin_workspace_effect("run", span, true)?
                                .is_some() =>
                    {
                        script_call = AstExpr::FuncCall(
                            "run".into(),
                            vec![AstExpr::String(format!("'{name}'"), span)],
                            span,
                        );
                        &script_call
                    }
                    _ => expr,
                };
                match expr {
                    AstExpr::CommandCall(name, args, _) if name.eq_ignore_ascii_case("syms") => {
                        self.declare_syms_bindings(args, true);
                    }
                    AstExpr::FuncCall(name, args, _) if name.eq_ignore_ascii_case("syms") => {
                        self.declare_syms_bindings(args, false);
                    }
                    _ => {}
                }
                let external_binding_effect =
                    self.stmt_expr_call_exposes_external_bindings(expr)?;
                let loads_external_bindings = matches!(
                    external_binding_effect,
                    Some(runmat_builtins::BuiltinWorkspaceEffect::LoadsExternalBindings)
                );
                // A semicolon hides display only. A call statement runs with
                // nargout = 0 whether displayed or suppressed: MIR selects it
                // for named calls, and a call through a variable or a dotted
                // member (`h()`, `s.g()`) is a statement subscript chain that
                // the executor invokes with nargout = 0 or indexes for a value.
                let requested_outputs = if loads_external_bindings {
                    RequestedOutputCount::Zero
                } else {
                    self.requested_outputs_for_expr_stmt(expr)?
                };
                let lowered = self.lower_expr_semantic_requested_in_context(
                    expr,
                    requested_outputs,
                    runmat_types::ObjectIndexingContext::Statement,
                )?;
                // Establish this scope's result binding only after resolving
                // the expression: an initial read of ans is still undefined.
                // Named-variable display and no-output calls never assign ans.
                // A suppressed statement assigns ans exactly like a displayed one.
                if lowered.emits_statement_output()
                    && !matches!(lowered.kind, HirExprKind::Binding(_))
                {
                    let binding = self.define_binding(
                        "ans",
                        BindingRole::ImplicitAns,
                        BindingStorage::Lexical,
                        span,
                    );
                    let BindingOwner::Function(function) = self.current_scope().owner else {
                        return Err(HirError::new("statement result has no function owner"));
                    };
                    self.assembly
                        .statement_result_bindings
                        .insert(function, binding);
                    self.record_mutation(
                        HirPlace::Binding(binding),
                        PlaceMutationKind::BindOrAssign,
                        AssignmentCreationPolicy::CreateBinding,
                        AssignmentShapePolicy::Exact,
                    );
                }
                let stmt = HirStmtKind::ExprStmt(lowered, *suppressed);
                if external_binding_effect.is_some() {
                    self.mark_external_bindings_visible();
                }
                stmt
            }
            AstStmt::Assign(name, expr, suppressed, _) => {
                let binding = self.binding_for_write(name, span);
                let place = HirPlace::Binding(binding);
                self.record_mutation(
                    place.clone(),
                    PlaceMutationKind::BindOrAssign,
                    AssignmentCreationPolicy::CreateBinding,
                    AssignmentShapePolicy::Exact,
                );
                // A direct brace RHS supplies the first requested output. Nested
                // expressions still require exactly one value.
                if matches!(expr, AstExpr::IndexCell(..)) {
                    let requested_outputs = RequestedOutputCount::Exactly(1);
                    HirStmtKind::MultiAssign(
                        crate::OutputTargetList {
                            requested_outputs,
                            targets: vec![crate::OutputTarget::Place(place)],
                        },
                        self.lower_statement_value_expr(expr, requested_outputs)?,
                        *suppressed,
                    )
                } else {
                    HirStmtKind::Assign(
                        place,
                        self.lower_statement_value_expr(expr, RequestedOutputCount::One)?,
                        *suppressed,
                    )
                }
            }
            AstStmt::MultiAssign(targets, expr, suppressed, _) => {
                if let [runmat_parser::MultiAssignTarget::LValue(lvalue)] = targets.as_slice() {
                    let deletion = lvalue_supports_deletion(lvalue) && is_empty_array_expr(expr);
                    let place = self.lower_lvalue_semantic(lvalue, span, deletion)?;
                    let kind = mutation_kind_for_place(&place, deletion);
                    let creation_policy = creation_policy_for_place(&place, deletion);
                    self.record_mutation(
                        place.clone(),
                        kind,
                        creation_policy,
                        AssignmentShapePolicy::MatlabCompatible,
                    );
                    if let Some(target) = sequence_target_from_place(place.clone()) {
                        return Ok(Some(HirStmtNode {
                            id: self.alloc_stmt_id(),
                            kind: HirStmtKind::SequenceAssign {
                                target,
                                value: self.lower_statement_value_expr(
                                    expr,
                                    RequestedOutputCount::DestinationSequenceCardinality,
                                )?,
                                suppressed: *suppressed,
                            },
                            span,
                        }));
                    }
                    return Ok(Some(HirStmtNode {
                        id: self.alloc_stmt_id(),
                        kind: HirStmtKind::Assign(
                            place,
                            self.lower_statement_value_expr(expr, RequestedOutputCount::One)?,
                            *suppressed,
                        ),
                        span,
                    }));
                }
                let lowered_targets = targets
                    .iter()
                    .map(|target| -> Result<crate::OutputTarget, HirError> {
                        match target {
                            runmat_parser::MultiAssignTarget::Discard => {
                                Ok(crate::OutputTarget::Discard)
                            }
                            runmat_parser::MultiAssignTarget::LValue(lvalue) => {
                                let place = self.lower_lvalue_semantic(lvalue, span, false)?;
                                let kind = mutation_kind_for_place(&place, false);
                                let creation_policy = creation_policy_for_place(&place, false);
                                self.record_mutation(
                                    place.clone(),
                                    kind,
                                    creation_policy,
                                    AssignmentShapePolicy::MatlabCompatible,
                                );
                                Ok(sequence_target_from_place(place.clone()).map_or(
                                    crate::OutputTarget::Place(place),
                                    crate::OutputTarget::Sequence,
                                ))
                            }
                        }
                    })
                    .collect::<Result<Vec<_>, HirError>>()?;
                let has_sequence_target = lowered_targets
                    .iter()
                    .any(|target| matches!(target, crate::OutputTarget::Sequence(_)));
                let requested_outputs = if has_sequence_target {
                    RequestedOutputCount::DestinationSequenceCardinality
                } else {
                    RequestedOutputCount::Exactly(lowered_targets.len())
                };
                HirStmtKind::MultiAssign(
                    crate::OutputTargetList {
                        requested_outputs,
                        targets: lowered_targets,
                    },
                    self.lower_statement_value_expr(expr, requested_outputs)?,
                    *suppressed,
                )
            }
            AstStmt::If {
                cond,
                then_body,
                elseif_blocks,
                else_body,
                ..
            } => HirStmtKind::If {
                cond: self.lower_expr_semantic(cond)?,
                then_body: self.lower_stmts_semantic(then_body)?,
                elseif_blocks: elseif_blocks
                    .iter()
                    .map(|(cond, body)| {
                        Ok((
                            self.lower_expr_semantic(cond)?,
                            self.lower_stmts_semantic(body)?,
                        ))
                    })
                    .collect::<Result<_, HirError>>()?,
                else_body: else_body
                    .as_ref()
                    .map(|body| self.lower_stmts_semantic(body))
                    .transpose()?,
            },
            AstStmt::While { cond, body, .. } => HirStmtKind::While {
                cond: self.lower_expr_semantic(cond)?,
                body: self.lower_stmts_semantic(body)?,
            },
            AstStmt::For {
                var, expr, body, ..
            } => {
                let binding =
                    self.define_binding(var, BindingRole::Local, BindingStorage::Lexical, span);
                HirStmtKind::For {
                    binding,
                    range: self.lower_expr_semantic(expr)?,
                    body: self.lower_stmts_semantic(body)?,
                }
            }
            AstStmt::ParFor {
                var,
                expr,
                maximum_workers,
                body,
                ..
            } => {
                let region = self.alloc_parallel_region_id();
                let binding =
                    self.define_binding(var, BindingRole::Local, BindingStorage::Lexical, span);
                HirStmtKind::ParFor {
                    region,
                    binding,
                    range: self.lower_expr_semantic(expr)?,
                    maximum_workers: maximum_workers
                        .as_ref()
                        .map(|value| self.lower_expr_semantic(value))
                        .transpose()?,
                    body: self.lower_stmts_semantic(body)?,
                }
            }
            AstStmt::Spmd { header, body, .. } => HirStmtKind::Spmd {
                region: self.alloc_parallel_region_id(),
                header: match header {
                    runmat_parser::SpmdHeader::Default => crate::parallel::SpmdHeader::Default,
                    runmat_parser::SpmdHeader::One(value) => {
                        crate::parallel::SpmdHeader::One(self.lower_expr_semantic(value)?)
                    }
                    runmat_parser::SpmdHeader::Two(first, second) => {
                        crate::parallel::SpmdHeader::Two(
                            self.lower_expr_semantic(first)?,
                            self.lower_expr_semantic(second)?,
                        )
                    }
                    runmat_parser::SpmdHeader::Three(first, second, third) => {
                        crate::parallel::SpmdHeader::Three(
                            self.lower_expr_semantic(first)?,
                            self.lower_expr_semantic(second)?,
                            self.lower_expr_semantic(third)?,
                        )
                    }
                },
                body: self.lower_stmts_semantic(body)?,
            },
            AstStmt::Global(names, _) => {
                let ids = names
                    .iter()
                    .map(|name| {
                        self.define_binding(name, BindingRole::Local, BindingStorage::Global, span)
                    })
                    .collect();
                HirStmtKind::Global(ids)
            }
            AstStmt::Persistent(names, _) => {
                let ids = names
                    .iter()
                    .map(|name| {
                        self.define_binding(
                            name,
                            BindingRole::Local,
                            BindingStorage::Persistent,
                            span,
                        )
                    })
                    .collect();
                HirStmtKind::Persistent(ids)
            }
            AstStmt::Break(_) => HirStmtKind::Break,
            AstStmt::Continue(_) => HirStmtKind::Continue,
            AstStmt::Return(_) => HirStmtKind::Return,
            AstStmt::Import { path, wildcard, .. } => HirStmtKind::Import(HirImport {
                path: qualified_name(path),
                wildcard: *wildcard,
                span,
            }),
            AstStmt::ImportFrom { from, names, .. } => {
                return self.lower_stmt_hir(&import_from_assignment(from, names, span));
            }
            AstStmt::Function { .. } | AstStmt::ClassDef { .. } => return Ok(None),
            AstStmt::Switch {
                expr,
                cases,
                otherwise,
                ..
            } => HirStmtKind::Switch {
                expr: self.lower_expr_semantic(expr)?,
                cases: cases
                    .iter()
                    .map(|(expr, body)| {
                        Ok((
                            self.lower_expr_semantic(expr)?,
                            self.lower_stmts_semantic(body)?,
                        ))
                    })
                    .collect::<Result<_, HirError>>()?,
                otherwise: otherwise
                    .as_ref()
                    .map(|body| self.lower_stmts_semantic(body))
                    .transpose()?,
            },
            AstStmt::TryCatch {
                try_body,
                catch_var,
                catch_body,
                ..
            } => {
                let catch_binding = catch_var.as_ref().map(|name| {
                    self.define_binding(name, BindingRole::Local, BindingStorage::Lexical, span)
                });
                HirStmtKind::TryCatch {
                    try_body: self.lower_stmts_semantic(try_body)?,
                    catch_binding,
                    catch_body: self.lower_stmts_semantic(catch_body)?,
                }
            }
            AstStmt::AssignLValue(lvalue, expr, suppressed, _) => {
                let deletion = lvalue_supports_deletion(lvalue) && is_empty_array_expr(expr);
                let place = self.lower_lvalue_semantic(lvalue, span, deletion)?;
                let kind = mutation_kind_for_place(&place, deletion);
                let creation_policy = creation_policy_for_place(&place, deletion);
                self.record_mutation(
                    place.clone(),
                    kind,
                    creation_policy,
                    AssignmentShapePolicy::MatlabCompatible,
                );
                HirStmtKind::Assign(
                    place,
                    self.lower_statement_value_expr(expr, RequestedOutputCount::One)?,
                    *suppressed,
                )
            }
        };
        Ok(Some(HirStmtNode {
            id: self.alloc_stmt_id(),
            kind,
            span,
        }))
    }

    fn lower_lvalue_semantic(
        &mut self,
        lvalue: &runmat_parser::LValue,
        span: Span,
        deletion: bool,
    ) -> Result<HirPlace, HirError> {
        use runmat_parser::LValue;
        Ok(match lvalue {
            LValue::Var(name) => HirPlace::Binding(self.binding_for_write(name, span)),
            LValue::Member(base, name) => {
                let lowered_base = if let AstExpr::Ident(class_name, _) = &**base {
                    if self.lookup_binding(class_name).is_none()
                        && self.class_id_for_unqualified_name(class_name).is_some()
                    {
                        self.classref_expr(class_name, base.span())?
                    } else {
                        self.lower_assignment_base_expr(
                            base,
                            span,
                            assignment_index_context(deletion),
                        )?
                    }
                } else if let AstExpr::MetaClass(class_name, _) = &**base {
                    self.classref_expr(class_name, base.span())?
                } else {
                    self.lower_assignment_base_expr(base, span, assignment_index_context(deletion))?
                };
                HirPlace::Member(Box::new(lowered_base), crate::MemberName(name.clone()))
            }
            LValue::MemberDynamic(base, name) => HirPlace::MemberDynamic(
                Box::new(self.lower_assignment_base_expr(
                    base,
                    span,
                    assignment_index_context(deletion),
                )?),
                Box::new(self.lower_expr_semantic(name)?),
            ),
            LValue::Index(base, indices) => HirPlace::Index(
                Box::new(self.lower_assignment_base_expr(
                    base,
                    span,
                    assignment_index_context(deletion),
                )?),
                self.lower_indexing_with_context(
                    indices,
                    IndexKind::Paren,
                    assignment_index_context(deletion),
                )?,
            ),
            LValue::IndexCell(base, indices) => HirPlace::IndexCell(
                Box::new(self.lower_assignment_base_expr(
                    base,
                    span,
                    assignment_index_context(deletion),
                )?),
                self.lower_indexing_with_context(
                    indices,
                    IndexKind::Brace,
                    assignment_index_context(deletion),
                )?,
            ),
        })
    }

    // An indexed class property needs the same receiver for reads and writes.
    // A local binding with the same name still takes precedence.
    fn static_property_receiver(
        &mut self,
        base: &AstExpr,
        name: &str,
    ) -> Result<Option<HirExpr>, HirError> {
        let Some(mut class) = self.unbound_qualified_member_base(base) else {
            return Ok(None);
        };
        if let AstExpr::Ident(alias, _) = base {
            if let Some(imported) = self.resolve_imported_class_name_target(alias, base.span())? {
                class = imported;
            }
        }
        if self.class_has_public_static_property(&class, name) {
            return self.classref_expr(&class, base.span()).map(Some);
        }
        Ok(None)
    }

    fn lower_assignment_base_expr(
        &mut self,
        expr: &AstExpr,
        span: Span,
        index_context: IndexResultContext,
    ) -> Result<HirExpr, HirError> {
        match expr {
            AstExpr::Ident(name, _) => {
                let binding = self.binding_for_write(name, span);
                Ok(HirExpr {
                    id: self.alloc_expr_id(),
                    kind: HirExprKind::Binding(binding),
                    span: expr.span(),
                })
            }
            AstExpr::Member(base, name, _) => Ok(HirExpr {
                id: self.alloc_expr_id(),
                kind: HirExprKind::Member {
                    base: Box::new(match self.static_property_receiver(base, name)? {
                        Some(receiver) => receiver,
                        None => self.lower_assignment_base_expr(base, span, index_context)?,
                    }),
                    member: crate::MemberName(name.clone()),
                    sequence_use: runmat_types::SequenceUse::RequireSingle,
                },
                span: expr.span(),
            }),
            AstExpr::MemberDynamic(base, name, _) => Ok(HirExpr {
                id: self.alloc_expr_id(),
                kind: HirExprKind::MemberDynamic {
                    base: Box::new(self.lower_assignment_base_expr(base, span, index_context)?),
                    member: Box::new(self.lower_expr_semantic(name)?),
                    sequence_use: runmat_types::SequenceUse::RequireSingle,
                },
                span: expr.span(),
            }),
            AstExpr::Index(base, indices, _) => Ok(HirExpr {
                id: self.alloc_expr_id(),
                kind: HirExprKind::Index(
                    Box::new(self.lower_assignment_base_expr(base, span, index_context)?),
                    self.lower_indexing_with_context(indices, IndexKind::Paren, index_context)?,
                ),
                span: expr.span(),
            }),
            AstExpr::IndexCell(base, indices, _) => Ok(HirExpr {
                id: self.alloc_expr_id(),
                kind: HirExprKind::Index(
                    Box::new(self.lower_assignment_base_expr(base, span, index_context)?),
                    self.lower_indexing_with_context(indices, IndexKind::Brace, index_context)?,
                ),
                span: expr.span(),
            }),
            _ => self.lower_expr_semantic(expr),
        }
    }

    fn record_mutation(
        &mut self,
        place: HirPlace,
        kind: PlaceMutationKind,
        creation_policy: AssignmentCreationPolicy,
        shape_policy: AssignmentShapePolicy,
    ) {
        self.hir_index.mutations.push(PlaceMutation {
            place,
            kind,
            creation_policy,
            shape_policy,
        });
    }

    fn lower_expr_semantic(&mut self, expr: &AstExpr) -> Result<HirExpr, HirError> {
        runmat_gc_api::safepoint_poll();
        self.lower_expr_semantic_requested(expr, RequestedOutputCount::One)
    }

    fn lower_expr_semantic_requested(
        &mut self,
        expr: &AstExpr,
        requested_outputs: RequestedOutputCount,
    ) -> Result<HirExpr, HirError> {
        self.lower_expr_semantic_requested_in_context(
            expr,
            requested_outputs,
            runmat_types::ObjectIndexingContext::Expression,
        )
    }

    fn lower_expr_semantic_requested_in_context(
        &mut self,
        expr: &AstExpr,
        requested_outputs: RequestedOutputCount,
        indexing_context: runmat_types::ObjectIndexingContext,
    ) -> Result<HirExpr, HirError> {
        if let AstExpr::Member(base, name, _) = expr {
            if let Some(call) =
                self.lower_external_static_method(base, name, &[], requested_outputs, expr.span())?
            {
                return Ok(call);
            }
        }
        if let Some(chain) =
            self.lower_subscript_chain(expr, requested_outputs, indexing_context)?
        {
            return Ok(chain);
        }
        let span = expr.span();
        let kind = match expr {
            AstExpr::Number(value, _) => HirExprKind::Number(value.clone()),
            AstExpr::ImaginaryNumber(value, _) => {
                let coefficient = value
                    .strip_suffix(&['i', 'I', 'j', 'J'][..])
                    .filter(|coefficient| !coefficient.is_empty())
                    .ok_or_else(|| {
                        HirError::new("invalid imaginary numeric literal")
                            .with_span(span)
                            .with_identifier("RunMat:ImaginaryLiteralInvalid")
                    })?;
                HirExprKind::ImaginaryNumber(coefficient.to_owned())
            }
            AstExpr::IntegerLiteral(value, _) => HirExprKind::IntegerLiteral(value.clone()),
            AstExpr::String(value, _) => HirExprKind::String(StringLiteral(value.clone())),
            AstExpr::NameValueArg(_, _, _) => {
                return Err(HirError::new(
                    "name-value arguments are only valid inside function calls",
                )
                .with_span(span)
                .with_identifier("RunMat:NameValueArgumentContext"));
            }
            AstExpr::Ident(name, _) => {
                if let Some(binding) = self.binding_for_read(name, span) {
                    HirExprKind::Binding(binding)
                } else if runmat_builtins::builtin_constant_catalog_entry_by_name(name).is_some()
                    && !self.current_scope().external_bindings_visible
                {
                    HirExprKind::Constant(SymbolName(name.clone()))
                } else if runmat_builtins::builtin_constant_catalog_entry_by_name(name).is_some()
                    && !runmat_builtins::builtin_catalog_entry_by_name(name)
                        .is_some_and(|entry| entry.descriptor.accepts_input_count(0))
                {
                    // Callable constants use the workspace-first call path below.
                    // Creating a lexical slot for a bare read would turn a later
                    // constructor call such as false(m,n) into scalar indexing.
                    HirExprKind::Binding(self.define_external_binding_for_read(name, span))
                } else if let Some(class_name) =
                    self.resolve_imported_static_property_target(name, span)?
                {
                    if self.current_scope().external_bindings_visible {
                        HirExprKind::WorkspaceFirstStaticProperty {
                            workspace_name: SymbolName(name.clone()),
                            class_name,
                            property: MemberName(name.clone()),
                        }
                    } else {
                        let class_ref = self.classref_expr(class_name.display_name(), span)?;
                        HirExprKind::Member {
                            base: Box::new(class_ref),
                            member: MemberName(name.clone()),
                            sequence_use: runmat_types::SequenceUse::RequireSingle,
                        }
                    }
                } else if is_builtin(name)
                    || self.resolve_scoped_function_name(name).is_some()
                    || self.external_function(name).is_some()
                    || self
                        .selected_bare_calls
                        .iter()
                        .any(|call| call.name == name)
                    || name == BUILD_TOOL_NAME
                    // A bare class or project function name calls it with no
                    // arguments, the same target `name()` resolves to.
                    || self.class_id_for_name(name).is_some()
                    || self.known_project_symbols.contains(name)
                    // An ambiguous wildcard import leaves the bare name to
                    // ordinary variable resolution.
                    || matches!(
                        self.resolve_imported_constructor_target(name, span),
                        Ok(Some(_))
                    )
                    // A bare imported function name (`import pkg.*` then
                    // `fn`) calls it, as `fn()` does.
                    || matches!(self.resolve_imported_call_target(name, span), Ok(Some(_)))
                {
                    let mut call = self.call_for_name(
                        name,
                        Vec::new(),
                        CallSyntax::Plain,
                        requested_outputs,
                        span,
                    )?;
                    call.bare_identifier = true;
                    if self.current_scope().external_bindings_visible {
                        call.workspace_first_name = Some(SymbolName(name.clone()));
                    }
                    HirExprKind::Call(call)
                } else if let Some(binding) = self.binding_or_external_for_read(name, span) {
                    HirExprKind::Binding(binding)
                } else {
                    // MATLAB resolves a name it cannot bind here when the
                    // statement runs, against the path and current folder at
                    // that moment (`cd sub; foo`, `addpath(p); foo`): a
                    // zero-argument call of the function found then, or
                    // "Unrecognized function or variable". Every compile-time
                    // resolver (imports included) has already declined it.
                    HirExprKind::Call(self.run_time_name_lookup(name, requested_outputs, span))
                }
            }
            AstExpr::FuncCall(name, authored_args, _) => {
                let has_name_value_args = authored_args
                    .iter()
                    .any(|arg| matches!(arg, AstExpr::NameValueArg(_, _, _)));
                let args: Vec<HirExpr> = self.lower_call_arguments_for_name(name, authored_args)?;
                if name == AWAIT_EXTENSION_NAME && args.len() == 1 {
                    if !self.runmat_extensions_enabled {
                        return Err(HirError::new(
                            "await is a RunMat extension and is available only in RunMat compatibility mode",
                        )
                        .with_span(span)
                        .with_identifier(IDENT_AWAIT_EXTENSION_DISABLED));
                    }
                    if !self.current_allows_await() {
                        return Err(HirError::new(
                            "await is only allowed in async functions or top-level script code",
                        )
                        .with_span(span)
                        .with_identifier(IDENT_AWAIT_CONTEXT_INVALID));
                    }
                    HirExprKind::Await(Box::new(args.into_iter().next().unwrap()))
                } else if name == SPAWN_EXTENSION_NAME && args.len() == 1 {
                    if !self.runmat_extensions_enabled {
                        return Err(HirError::new(
                            "spawn is a RunMat extension and is available only in RunMat compatibility mode",
                        )
                        .with_span(span)
                        .with_identifier(IDENT_SPAWN_EXTENSION_DISABLED));
                    }
                    let arg = args.into_iter().next().unwrap();
                    if self.spawn_arg_captures_lexical_binding(&arg) {
                        return Err(HirError::new(
                            "spawn cannot capture outer lexical bindings in this context",
                        )
                        .with_span(span)
                        .with_identifier(IDENT_SPAWN_LEXICAL_CAPTURE_UNSUPPORTED));
                    }
                    HirExprKind::Spawn(Box::new(arg))
                } else if matches!(name.as_str(), NARGIN_BUILTIN_NAME | NARGOUT_BUILTIN_NAME) {
                    HirExprKind::Call(self.call_for_name(
                        name,
                        args,
                        CallSyntax::Plain,
                        requested_outputs,
                        span,
                    )?)
                } else if let Some(binding) = self.binding_for_read(name, span) {
                    self.binding_call_expr_kind(
                        binding,
                        args,
                        requested_outputs,
                        indexing_context,
                        span,
                        has_name_value_args,
                    )
                } else {
                    let mut call =
                        self.call_for_name(name, args, CallSyntax::Plain, requested_outputs, span)?;
                    if matches!(&call.callee, HirCallableRef::Builtin(id) if id.0 == RUN_BUILTIN_NAME)
                    {
                        call.authored_arguments = Some(authored_call_arguments(authored_args));
                    }
                    if self.current_scope().external_bindings_visible {
                        call.workspace_first_name = Some(SymbolName(name.clone()));
                    }
                    // The typed call has now been resolved after its arguments.
                    // A nested current-workspace eval/run can expose a name to
                    // later operands or statements just as a top-level call can;
                    // shadowed/imported calls and evalin on another workspace
                    // must not grant that visibility.
                    if self
                        .stmt_expr_call_exposes_external_bindings(expr)?
                        .is_some()
                    {
                        self.mark_external_bindings_visible();
                    }
                    HirExprKind::Call(call)
                }
            }
            AstExpr::SuperConstructorCall {
                current_class,
                super_class,
                args,
                ..
            }
            | AstExpr::SuperMethodCall {
                current_class,
                super_class,
                args,
                ..
            } => {
                let lowered_args = self.lower_call_arguments(args)?;
                let current_class = self.bound_super_caller(current_class, span)?;
                let super_class = qualified_name(
                    &super_class
                        .split('.')
                        .map(str::to_owned)
                        .collect::<Vec<_>>(),
                );
                // In an assignment the parser sees receiver@Parent(...) as a
                // method call. Only a constructor's output names its receiver.
                let (callee, syntax) = match expr {
                    AstExpr::SuperMethodCall { method, .. }
                        if self
                            .active_class_method
                            .as_ref()
                            .and_then(|(_, _, out)| out.as_ref())
                            != Some(method) =>
                    {
                        (
                            HirCallableRef::SuperMethod {
                                current_class,
                                super_class,
                                method: SymbolName(method.clone()),
                            },
                            CallSyntax::Method,
                        )
                    }
                    _ => (
                        HirCallableRef::SuperConstructor {
                            current_class,
                            super_class,
                        },
                        CallSyntax::Plain,
                    ),
                };
                HirExprKind::Call(HirCall {
                    callee,
                    args: lowered_args,
                    authored_arguments: None,
                    syntax,
                    requested_outputs,
                    workspace_first_name: None,
                    bare_identifier: false,
                })
            }
            AstExpr::CommandCall(name, args, _) => HirExprKind::CommandCall(HirCommandCall {
                command: self
                    .call_for_name(
                        name,
                        Vec::new(),
                        CallSyntax::Plain,
                        RequestedOutputCount::Zero,
                        span,
                    )?
                    .callee,
                args: args
                    .iter()
                    .map(|arg| {
                        if name == BUILD_TOOL_NAME {
                            if let Ok(word) = runmat_parser::build_tool::command_word(arg) {
                                return CommandArgument::Word(SymbolName(word));
                            }
                        }
                        command_argument(arg)
                    })
                    .collect(),
            }),
            AstExpr::FuncHandle(name, _) => {
                // Only a lexical receiver makes this a bound handle. Package
                // and static class names retain ordinary handle resolution.
                if let Some((receiver, method)) = name.split_once('.') {
                    if !method.contains('.') && self.lookup_binding(receiver).is_some() {
                        let args = AstExpr::IndexCell(
                            Box::new(AstExpr::Ident("varargin".into(), span)),
                            vec![AstExpr::Colon(span)],
                            span,
                        );
                        let body = AstExpr::DottedInvoke(
                            Box::new(AstExpr::Ident(receiver.into(), span)),
                            method.into(),
                            vec![args],
                            span,
                        );
                        return self.lower_expr_semantic_requested_in_context(
                            &AstExpr::AnonFunc {
                                params: vec!["varargin".into()],
                                body: Box::new(body),
                                text: format!("@{name}"),
                                span,
                            },
                            requested_outputs,
                            indexing_context,
                        );
                    }
                }
                let target = self.resolve_function_handle_target(name, span)?;
                self.hir_index
                    .function_handles
                    .push(crate::FunctionHandleResolution {
                        name: qualified_name(
                            &name.split('.').map(ToString::to_string).collect::<Vec<_>>(),
                        ),
                        target: target.clone(),
                        span,
                        source: Some(self.assembly.modules[self.module.0].source_id),
                    });
                HirExprKind::FunctionHandle(target)
            }
            AstExpr::AnonFunc {
                params,
                body,
                text,
                span,
            } => {
                let function_id = self.take_function_id();
                let function = self.with_scope(
                    function_id,
                    WorkspaceVisibility::Hidden,
                    FunctionModifiers::default(),
                    false,
                    |ctx| {
                        // `@(~, x)` ignores an input: each `~` gets its own
                        // compiler-owned slot (`$` cannot appear in source
                        // names), so the body can never read it and two
                        // ignored inputs do not share a binding.
                        let param_ids = params
                            .iter()
                            .enumerate()
                            .map(|(index, param)| {
                                let name = if param == "~" {
                                    format!("__runmat$anon_ignored_{}_{index}", function_id.0)
                                } else {
                                    param.clone()
                                };
                                ctx.define_binding(
                                    &name,
                                    BindingRole::Parameter,
                                    BindingStorage::Lexical,
                                    *span,
                                )
                            })
                            .collect::<Vec<_>>();
                        let varargin = params.iter().position(|p| p == "varargin");
                        if varargin.is_some_and(|index| index + 1 != params.len()) {
                            return Err(HirError::new(
                                "varargin must be the last anonymous function input",
                            )
                            .with_span(*span));
                        }
                        // `$` is not a source identifier character, so a
                        // parameter or captured lexical binding cannot shadow
                        // either compiler-owned result slot.
                        let output_name = format!("__runmat$anon_outputs_{}", function_id.0);
                        let nargout_name = format!("__runmat$anon_nargout_{}", function_id.0);
                        let output_id = ctx.define_binding(
                            &output_name,
                            BindingRole::Output,
                            BindingStorage::Lexical,
                            *span,
                        );
                        let nargout_id = ctx.define_binding(
                            &nargout_name,
                            BindingRole::Local,
                            BindingStorage::Lexical,
                            *span,
                        );
                        // The existing typed varargout destination determines
                        // the callback's requested count before its body call.
                        // It also publishes each result through the same
                        // prepared sequence and rooted function ABI as named
                        // `[varargout{1:nargout}] = ...` forwarding.
                        let body_span = body.span();
                        let forwarding = AstStmt::MultiAssign(
                            vec![runmat_parser::MultiAssignTarget::LValue(
                                runmat_parser::LValue::IndexCell(
                                    Box::new(AstExpr::Ident(output_name, body_span)),
                                    vec![AstExpr::Range(
                                        Box::new(AstExpr::Number("1".into(), body_span)),
                                        None,
                                        Box::new(AstExpr::Ident(nargout_name.clone(), body_span)),
                                        body_span,
                                    )],
                                ),
                            )],
                            *body.clone(),
                            true,
                            body_span,
                        );
                        // Called with nargout = 0 (a statement `f()` / `f();`),
                        // the body runs as a statement: a call body runs at
                        // nargout = 0, and its value, when it has one, is the
                        // frame's ans, which the caller receives as the
                        // optional first output.
                        let destination = AstStmt::If {
                            cond: AstExpr::Binary(
                                Box::new(AstExpr::Ident(nargout_name, body_span)),
                                runmat_parser::BinOp::Equal,
                                Box::new(AstExpr::Number("0".into(), body_span)),
                                body_span,
                            ),
                            then_body: vec![AstStmt::ExprStmt(*body.clone(), true, body_span)],
                            elseif_blocks: Vec::new(),
                            else_body: Some(vec![forwarding]),
                            span: body_span,
                        };
                        let stmt = ctx.lower_stmt_hir(&destination)?.ok_or_else(|| {
                            HirError::new("anonymous result forwarding produced no statement")
                        })?;
                        let locals = ctx.binding_ids_for_owner(function_id);
                        Ok(HirFunction {
                            imports: ctx.scoped_imports().to_vec(),
                            source_text: Some(text.clone()),
                            id: function_id,
                            module: ctx.module,
                            parent: match ctx.scopes[ctx.scopes.len() - 2].owner {
                                BindingOwner::Function(parent) => Some(parent),
                                BindingOwner::Module(_) => None,
                            },
                            enclosing_class: None,
                            name: FunctionName(format!("anonymous#{}", function_id.0)),
                            kind: FunctionKind::Anonymous,
                            params: param_ids.clone(),
                            outputs: vec![output_id],
                            abi: FunctionAbi {
                                varargin: varargin.map(|index| param_ids[index]),
                                fixed_inputs: param_ids,
                                fixed_outputs: vec![output_id],
                                varargout: Some(output_id),
                                implicit_nargin: None,
                                implicit_nargout: Some(nargout_id),
                                ordered_inputs: None,
                            },
                            argument_validations: vec![],
                            locals,
                            captures: ctx.captures.remove(&function_id).unwrap_or_default(),
                            modifiers: FunctionModifiers::default(),
                            body: HirBlock {
                                statements: vec![stmt],
                            },
                            span: *span,
                        })
                    },
                )?;
                self.assembly.functions.push(function);
                HirExprKind::AnonymousFunction(function_id)
            }
            AstExpr::Unary(op, inner, _) => {
                HirExprKind::Unary(unary_op(*op), Box::new(self.lower_expr_semantic(inner)?))
            }
            AstExpr::Binary(left, op, right, _) => HirExprKind::Binary(
                Box::new(self.lower_expr_semantic(left)?),
                binary_op(*op),
                Box::new(self.lower_expr_semantic(right)?),
            ),
            AstExpr::Tensor(rows, _) => HirExprKind::Tensor(
                rows.iter()
                    .map(|row| {
                        row.iter()
                            .map(|expr| self.lower_aggregate_element(expr))
                            .collect()
                    })
                    .collect::<Result<_, _>>()?,
            ),
            AstExpr::Cell(rows, _) => HirExprKind::Cell(
                rows.iter()
                    .map(|row| {
                        row.iter()
                            .map(|expr| self.lower_aggregate_element(expr))
                            .collect()
                    })
                    .collect::<Result<_, _>>()?,
            ),
            AstExpr::StructLiteral(fields, _) => HirExprKind::StructLiteral(
                fields
                    .iter()
                    .map(|(name, expr)| {
                        Ok((
                            crate::MemberName(name.clone()),
                            self.lower_expr_semantic(expr)?,
                        ))
                    })
                    .collect::<Result<_, HirError>>()?,
            ),
            AstExpr::ObjectLiteral(class_name, fields, _) => HirExprKind::ObjectLiteral {
                class_name: qualified_name(
                    &class_name
                        .split('.')
                        .map(|segment| segment.to_string())
                        .collect::<Vec<_>>(),
                ),
                fields: fields
                    .iter()
                    .map(|(name, expr)| {
                        Ok((
                            crate::MemberName(name.clone()),
                            self.lower_expr_semantic(expr)?,
                        ))
                    })
                    .collect::<Result<_, HirError>>()?,
            },
            AstExpr::Index(base, indices, _) => {
                let root = Box::new(self.lower_expr_semantic(base)?);
                let indexing = self.lower_indexing(indices, IndexKind::Paren)?;
                if indexing.components.iter().any(|component| matches!(component, IndexComponent::Expr(argument) if argument.expands_call_argument_sequence())) {
                    HirExprKind::SubscriptChain(crate::HirSubscriptChain {
                        root,
                        steps: vec![crate::HirSubscriptStep::Index(indexing)],
                        sequence_use: runmat_types::SequenceUse::from_requested_outputs(requested_outputs),
                        context: indexing_context,
                    })
                } else {
                    HirExprKind::Index(root, indexing)
                }
            }
            AstExpr::IndexCell(base, indices, _) => self.lower_brace_read(
                base,
                indices,
                runmat_types::SequenceUse::from_requested_outputs(requested_outputs),
                indexing_context,
            )?,
            AstExpr::Range(start, step, end, _) => HirExprKind::Range(
                Box::new(self.lower_expr_semantic(start)?),
                step.as_ref()
                    .map(|step| self.lower_expr_semantic(step).map(Box::new))
                    .transpose()?,
                Box::new(self.lower_expr_semantic(end)?),
            ),
            AstExpr::Colon(_) => HirExprKind::Colon,
            AstExpr::EndKeyword(_) => HirExprKind::End,
            AstExpr::Member(base, name, _) => {
                // A package function named without parentheses
                // (`parallel.defaultProfile`) is a call with no arguments, as
                // the parenthesized form is.
                if let Some(package) = self.unbound_qualified_member_base(base) {
                    let qualified_name = format!("{package}.{name}");
                    if self.class_id_for_name(&package).is_none()
                        && self.external_class_declaration(&package).is_none()
                        && (is_builtin(&qualified_name)
                            || self.external_function(&qualified_name).is_some()
                            || self.known_project_symbols.contains(&qualified_name)
                            || self.resolve_scoped_function_name(&qualified_name).is_some())
                    {
                        return Ok(HirExpr {
                            id: self.alloc_expr_id(),
                            kind: HirExprKind::Call(self.call_for_name(
                                &qualified_name,
                                Vec::new(),
                                CallSyntax::Plain,
                                requested_outputs,
                                span,
                            )?),
                            span,
                        });
                    }
                }
                let lowered_base = if let AstExpr::Ident(class_name, _) = &**base {
                    if self.lookup_binding(class_name).is_none() {
                        if let Some(qualified) =
                            self.resolve_imported_class_name_target(class_name, base.span())?
                        {
                            self.classref_expr(&qualified, base.span())?
                        } else if self.class_id_for_unqualified_name(class_name).is_some() {
                            self.classref_expr(class_name, base.span())?
                        } else {
                            self.lower_expr_semantic(base)?
                        }
                    } else {
                        self.lower_expr_semantic(base)?
                    }
                } else if let Some(qualified_base) = self.unbound_qualified_member_base(base) {
                    if self.class_id_for_name(&qualified_base).is_some()
                        || self
                            .external_class_declaration(&qualified_base)
                            .is_some_and(|class| {
                                class.properties.iter().any(|property| {
                                    property.name.0.as_str() == name.as_str()
                                        && property.attributes.is_static
                                        && property.attributes.get_access == MemberAccess::Public
                                })
                            })
                    {
                        self.classref_expr(&qualified_base, base.span())?
                    } else {
                        self.lower_expr_semantic(base)?
                    }
                } else if let AstExpr::MetaClass(class_name, _) = &**base {
                    self.classref_expr(class_name, base.span())?
                } else {
                    self.lower_expr_semantic(base)?
                };
                HirExprKind::Member {
                    base: Box::new(lowered_base),
                    member: crate::MemberName(name.clone()),
                    sequence_use: runmat_types::SequenceUse::from_requested_outputs(
                        requested_outputs,
                    ),
                }
            }
            AstExpr::MemberDynamic(base, name, _) => HirExprKind::MemberDynamic {
                base: Box::new(self.lower_expr_semantic(base)?),
                member: Box::new(self.lower_expr_semantic(name)?),
                sequence_use: runmat_types::SequenceUse::from_requested_outputs(requested_outputs),
            },
            AstExpr::DottedInvoke(base, name, args, _)
            | AstExpr::MethodCall(base, name, args, _) => {
                if let Some(receiver) = self.static_property_receiver(base, name)? {
                    let property = HirExpr {
                        id: self.alloc_expr_id(),
                        kind: HirExprKind::Member {
                            base: Box::new(receiver),
                            member: crate::MemberName(name.clone()),
                            sequence_use: runmat_types::SequenceUse::RequireSingle,
                        },
                        span: base.span(),
                    };
                    return Ok(HirExpr {
                        id: self.alloc_expr_id(),
                        kind: HirExprKind::Index(
                            Box::new(property),
                            self.lower_indexing(args, IndexKind::Paren)?,
                        ),
                        span,
                    });
                }
                if let Some(call) =
                    self.lower_external_static_method(base, name, args, requested_outputs, span)?
                {
                    return Ok(call);
                }
                if let AstExpr::MetaClass(class_name, _) = &**base {
                    let mut call_args = vec![self.classref_expr(class_name, base.span())?];
                    call_args.extend(self.lower_call_arguments(args)?);
                    return Ok(HirExpr {
                        id: self.alloc_expr_id(),
                        kind: HirExprKind::Call(self.call_for_name(
                            name,
                            call_args,
                            CallSyntax::Method,
                            requested_outputs,
                            span,
                        )?),
                        span,
                    });
                }
                if let AstExpr::Ident(class_name, _) = &**base {
                    if self.lookup_binding(class_name).is_none()
                        && (self.class_id_for_unqualified_name(class_name).is_some()
                            || self
                                .resolve_imported_class_name_target(class_name, base.span())?
                                .is_some())
                    {
                        let classref = if let Some(qualified) =
                            self.resolve_imported_class_name_target(class_name, base.span())?
                        {
                            self.classref_expr(&qualified, base.span())?
                        } else {
                            self.classref_expr(class_name, base.span())?
                        };
                        let mut call_args = vec![classref];
                        call_args.extend(self.lower_call_arguments(args)?);
                        return Ok(HirExpr {
                            id: self.alloc_expr_id(),
                            kind: HirExprKind::Call(self.call_for_name(
                                name,
                                call_args,
                                CallSyntax::Method,
                                requested_outputs,
                                span,
                            )?),
                            span,
                        });
                    }
                    let qualified_name = format!("{class_name}.{name}");
                    if self.lookup_binding(class_name).is_none() && is_builtin(&qualified_name) {
                        let call_args =
                            self.lower_call_arguments_for_name(&qualified_name, args)?;
                        return Ok(HirExpr {
                            id: self.alloc_expr_id(),
                            kind: HirExprKind::Call(self.call_for_name(
                                &qualified_name,
                                call_args,
                                CallSyntax::Plain,
                                requested_outputs,
                                span,
                            )?),
                            span,
                        });
                    }
                    if self.lookup_binding(class_name).is_none() {
                        let call_args =
                            self.lower_call_arguments_for_name(&qualified_name, args)?;
                        return Ok(HirExpr {
                            id: self.alloc_expr_id(),
                            kind: HirExprKind::Call(self.call_for_name(
                                &qualified_name,
                                call_args,
                                CallSyntax::Plain,
                                requested_outputs,
                                span,
                            )?),
                            span,
                        });
                    }
                }
                if let Some(qualified_base) = self.unbound_qualified_member_base(base) {
                    let qualified_name = format!("{qualified_base}.{name}");
                    let call_args = self.lower_call_arguments_for_name(&qualified_name, args)?;
                    return Ok(HirExpr {
                        id: self.alloc_expr_id(),
                        kind: HirExprKind::Call(self.call_for_name(
                            &qualified_name,
                            call_args,
                            CallSyntax::Plain,
                            requested_outputs,
                            span,
                        )?),
                        span,
                    });
                }
                let mut call_args = vec![self.lower_expr_semantic(base)?];
                call_args.extend(self.lower_call_arguments(args)?);
                HirExprKind::Call(self.call_for_name(
                    name,
                    call_args,
                    CallSyntax::Method,
                    requested_outputs,
                    span,
                )?)
            }
            AstExpr::MetaClass(name, _) => {
                if let Ok(identity) = ClassIdentity::new(name.as_str()) {
                    self.hir_index
                        .class_literals
                        .push((self.assembly.modules[self.module.0].source_id, identity));
                }
                HirExprKind::MetaClass(QualifiedName(vec![SymbolName(name.clone())]))
            }
        };
        Ok(HirExpr {
            id: self.alloc_expr_id(),
            kind,
            span,
        })
    }

    fn lower_indexing(
        &mut self,
        indices: &[AstExpr],
        kind: IndexKind,
    ) -> Result<IndexingSemantics, HirError> {
        if kind == IndexKind::Paren {
            self.lower_parentheses_arguments(indices)
        } else {
            self.lower_indexing_with_context(indices, kind, IndexResultContext::ReadSingle)
        }
    }

    fn lower_parentheses_arguments(
        &mut self,
        indices: &[AstExpr],
    ) -> Result<IndexingSemantics, HirError> {
        self.lower_indexing_with_context(indices, IndexKind::Paren, IndexResultContext::ReadSingle)
    }

    fn lower_call_arguments_for_name(
        &mut self,
        _name: &str,
        args: &[AstExpr],
    ) -> Result<Vec<HirExpr>, HirError> {
        self.lower_call_arguments(args)
    }

    fn lower_call_arguments(&mut self, args: &[AstExpr]) -> Result<Vec<HirExpr>, HirError> {
        let mut lowered = Vec::new();
        for arg in args {
            if let AstExpr::NameValueArg(name, value, span) = arg {
                let name_span = Span {
                    start: span.start,
                    end: span.start.saturating_add(name.len()).min(span.end),
                };
                lowered.push(HirExpr {
                    id: self.alloc_expr_id(),
                    kind: HirExprKind::String(StringLiteral(name.clone())),
                    span: name_span,
                });
                lowered.push(self.lower_name_value_argument_value(value)?);
            } else {
                lowered.push(self.lower_call_argument(arg, RequestedOutputCount::One)?);
            }
        }
        Ok(lowered)
    }

    fn lower_brace_read(
        &mut self,
        base: &AstExpr,
        indices: &[AstExpr],
        sequence_use: runmat_types::SequenceUse,
        context: runmat_types::ObjectIndexingContext,
    ) -> Result<HirExprKind, HirError> {
        let root = Box::new(self.lower_expr_semantic(base)?);
        let mut indexing = self.lower_indexing_with_context(
            indices,
            IndexKind::Brace,
            IndexResultContext::ReadCommaList,
        )?;
        // A selector may supply several indices. Capture it in source order
        // before applying the caller's output policy to the selected cells.
        if indexing.components.iter().any(|component| {
            matches!(component, IndexComponent::Expr(argument) if argument.expands_call_argument_sequence())
        }) {
            return Ok(HirExprKind::SubscriptChain(crate::HirSubscriptChain {
                root,
                steps: vec![crate::HirSubscriptStep::Index(indexing)],
                sequence_use,
                context,
            }));
        }
        if sequence_use == runmat_types::SequenceUse::ExpandAll {
            indexing.result_context = IndexResultContext::FunctionArgumentExpansion;
        }
        Ok(HirExprKind::Index(root, indexing))
    }

    fn lower_name_value_argument_value(&mut self, value: &AstExpr) -> Result<HirExpr, HirError> {
        if let AstExpr::IndexCell(base, indices, _) = value {
            return Ok(HirExpr {
                id: self.alloc_expr_id(),
                kind: self.lower_brace_read(
                    base,
                    indices,
                    runmat_types::SequenceUse::RequireSingle,
                    runmat_types::ObjectIndexingContext::Expression,
                )?,
                span: value.span(),
            });
        }
        self.lower_expr_semantic_requested(value, RequestedOutputCount::One)
    }

    fn lower_call_argument(
        &mut self,
        arg: &AstExpr,
        requested_outputs: RequestedOutputCount,
    ) -> Result<HirExpr, HirError> {
        if let AstExpr::IndexCell(base, indices, _) = arg {
            return Ok(HirExpr {
                id: self.alloc_expr_id(),
                kind: self.lower_brace_read(
                    base,
                    indices,
                    runmat_types::SequenceUse::ExpandAll,
                    runmat_types::ObjectIndexingContext::Expression,
                )?,
                span: arg.span(),
            });
        }
        let mut lowered = self.lower_expr_semantic_requested(arg, requested_outputs)?;
        match &mut lowered.kind {
            HirExprKind::Member { sequence_use, .. }
            | HirExprKind::MemberDynamic { sequence_use, .. } => {
                *sequence_use = runmat_types::SequenceUse::ExpandAll;
            }
            HirExprKind::SubscriptChain(chain) if chain.terminal_expands_sequence() => {
                chain.sequence_use = runmat_types::SequenceUse::ExpandAll;
            }
            _ => {}
        }
        Ok(lowered)
    }

    fn lower_aggregate_element(&mut self, expression: &AstExpr) -> Result<HirExpr, HirError> {
        let mut lowered =
            self.lower_expr_semantic_requested(expression, RequestedOutputCount::One)?;
        match &mut lowered.kind {
            HirExprKind::Member { sequence_use, .. }
            | HirExprKind::MemberDynamic { sequence_use, .. } => {
                *sequence_use = runmat_types::SequenceUse::ExpandAll;
            }
            HirExprKind::SubscriptChain(chain) if chain.terminal_expands_sequence() => {
                chain.sequence_use = runmat_types::SequenceUse::ExpandAll;
            }
            _ => {}
        }
        Ok(lowered)
    }

    fn lower_indexing_with_context(
        &mut self,
        indices: &[AstExpr],
        kind: IndexKind,
        result_context: IndexResultContext,
    ) -> Result<IndexingSemantics, HirError> {
        Ok(IndexingSemantics {
            kind,
            components: indices
                .iter()
                .map(|expr| {
                    Ok(match expr {
                        AstExpr::Colon(_) => IndexComponent::Colon,
                        _ => {
                            if let Some(offset) = ast_end_relative_offset(expr) {
                                IndexComponent::End { dim: None, offset }
                            } else {
                                IndexComponent::Expr(
                                    self.lower_call_argument(expr, RequestedOutputCount::One)?,
                                )
                            }
                        }
                    })
                })
                .collect::<Result<_, HirError>>()?,
            result_context,
        })
    }

    fn classref_expr(&mut self, class_name: &str, span: Span) -> Result<HirExpr, HirError> {
        let arg = HirExpr {
            id: self.alloc_expr_id(),
            kind: HirExprKind::String(StringLiteral(class_name.to_string())),
            span,
        };
        Ok(HirExpr {
            id: self.alloc_expr_id(),
            kind: HirExprKind::Call(self.call_for_name(
                "classref",
                vec![arg],
                CallSyntax::Plain,
                RequestedOutputCount::One,
                span,
            )?),
            span,
        })
    }

    /// A bare name that no compile-time resolver binds: a dynamic call that
    /// the VM resolves when the statement runs.
    fn run_time_name_lookup(
        &mut self,
        name: &str,
        requested_outputs: RequestedOutputCount,
        span: Span,
    ) -> HirCall {
        let qualified_call_name = qualified_name(&[name.to_string()]);
        let callee = HirCallableRef::Unresolved(qualified_call_name.clone());
        self.hir_index.calls.push(CallResolution {
            has_arguments: false,
            name: qualified_call_name,
            callee: callee.clone(),
            queried_class: None,
            kind: CallKind::Dynamic,
            syntax: CallSyntax::Plain,
            requested_outputs,
            span,
            source: Some(self.assembly.modules[self.module.0].source_id),
        });
        HirCall {
            callee,
            args: Vec::new(),
            authored_arguments: None,
            syntax: CallSyntax::Plain,
            requested_outputs,
            // assignin and eval can create a caller-local variable after
            // lowering. Consult only the current frame before path lookup.
            workspace_first_name: Some(SymbolName(name.to_owned())),
            bare_identifier: true,
        }
    }

    // Preserve the authored spelling before a case-insensitive builtin
    // lookup canonicalizes a project constructor or function.
    fn has_case_distinct_project_target(&self, name: &str) -> bool {
        self.known_project_symbols.contains(name)
            && runmat_builtins::builtin_id_by_name(name).is_some_and(|id| id.0 != name)
    }

    fn call_for_name(
        &mut self,
        name: &str,
        args: Vec<HirExpr>,
        syntax: CallSyntax,
        requested_outputs: RequestedOutputCount,
        span: Span,
    ) -> Result<HirCall, HirError> {
        let qualified_call_name =
            qualified_name(&name.split('.').map(ToString::to_string).collect::<Vec<_>>());
        let method_like_syntax = matches!(syntax, CallSyntax::Method | CallSyntax::DottedInvoke);
        let imported_constructor = if !method_like_syntax {
            self.resolve_imported_constructor_target(name, span)?
        } else {
            None
        };
        let constructor_class = if !method_like_syntax {
            imported_constructor
                .as_ref()
                .map(|(_, class_id)| *class_id)
                .or_else(|| self.class_id_for_name(name))
        } else {
            None
        };
        let constructor_name_override = imported_constructor
            .as_ref()
            .map(|(qualified, _)| qualified.as_str());
        let (callee, kind) = if let Some(class) = constructor_class {
            let constructor_name = constructor_name_override.unwrap_or(name);
            let constructor_qualified_name = qualified_name(
                &constructor_name
                    .split('.')
                    .map(ToString::to_string)
                    .collect::<Vec<_>>(),
            );
            (
                HirCallableRef::Unresolved(constructor_qualified_name),
                CallKind::Constructor(class),
            )
        } else if let Some(function) = self.resolve_scoped_function_name(name) {
            (
                HirCallableRef::Function(function),
                CallKind::DirectFunction(function),
            )
        } else if let Some(function) = self.external_function(name) {
            (
                HirCallableRef::ExternalFunction {
                    function: *function,
                    display_name: name.into(),
                },
                CallKind::DirectFunction(*function),
            )
        } else if let Some(builtin) = self.imported_dotted_builtin(name, span)? {
            // `import matlab.buildtool.tasks.MexTask; MexTask.forEachFile(...)`
            // calls the builtin the fully qualified spelling names.
            (
                HirCallableRef::Builtin(builtin.clone()),
                CallKind::Builtin(builtin),
            )
        } else if method_like_syntax {
            (
                HirCallableRef::Unresolved(qualified_call_name.clone()),
                CallKind::Dynamic,
            )
        } else if let Some(def_path) = self.explicit_import_call_target(name) {
            // An explicit import (`import pkg.Matches`) names its leaf exactly,
            // so it takes precedence over a builtin whose name differs only in
            // case (`matches`), as MATLAB's import precedence requires.
            (
                HirCallableRef::Imported(def_path.clone()),
                CallKind::PackageFunction(def_path),
            )
        } else if self.has_case_distinct_project_target(name) {
            let path = def_path_for_import_path(&qualified_call_name);
            (
                HirCallableRef::Imported(path.clone()),
                CallKind::PackageFunction(path),
            )
        } else if name.starts_with(char::is_uppercase)
            && runmat_builtins::builtin_id_by_name(name).is_some_and(|id| id.0 != name)
            && self.scoped_imports().iter().any(|import| import.wildcard)
        {
            // Preserve Date vs date until the selected loader can check the class.
            (
                HirCallableRef::Unresolved(qualified_call_name.clone()),
                CallKind::Dynamic,
            )
        } else if is_builtin(name) {
            let builtin = runmat_builtins::builtin_id_by_name(name)
                .unwrap_or_else(|| BuiltinId(name.to_string()));
            (
                HirCallableRef::Builtin(builtin.clone()),
                CallKind::Builtin(builtin),
            )
        } else if self.known_project_symbols.contains(name) {
            let path = def_path_for_import_path(&qualified_call_name);
            (
                HirCallableRef::Imported(path.clone()),
                CallKind::PackageFunction(path),
            )
        } else if let Some(def_path) = self.resolve_imported_call_target(name, span)? {
            (
                HirCallableRef::Imported(def_path.clone()),
                CallKind::PackageFunction(def_path),
            )
        } else {
            (
                HirCallableRef::Unresolved(qualified_call_name.clone()),
                CallKind::Dynamic,
            )
        };
        let queried_class = match (&callee, args.as_slice()) {
            (HirCallableRef::Builtin(id), [arg])
                if !method_like_syntax
                    && matches!(
                        id.0.as_str(),
                        "methods"
                            | "properties"
                            | "superclasses"
                            | "enumeration"
                            | "metaclass_literal"
                    ) =>
            {
                match &arg.kind {
                    HirExprKind::String(name) => ClassIdentity::new(name.runtime_text()).ok(),
                    _ => None,
                }
            }
            _ => None,
        };
        self.hir_index.calls.push(CallResolution {
            has_arguments: !args.is_empty(),
            queried_class,
            name: qualified_call_name,
            callee: callee.clone(),
            kind,
            syntax: syntax.clone(),
            requested_outputs,
            span,
            source: Some(self.assembly.modules[self.module.0].source_id),
        });
        Ok(HirCall {
            callee,
            args,
            authored_arguments: None,
            syntax,
            requested_outputs,
            workspace_first_name: None,
            bare_identifier: false,
        })
    }

    fn resolve_imported_constructor_target(
        &self,
        name: &str,
        span: Span,
    ) -> Result<Option<(String, ClassId)>, HirError> {
        let imports = self.scoped_imports();
        let specific_candidates: Vec<String> = imports
            .iter()
            .filter(|import| {
                !import.wildcard && import.path.0.last().map(|part| part.0.as_str()) == Some(name)
            })
            .map(|import| Self::qualified_name_string(&import.path))
            .collect();
        let specific_matches: Vec<(String, ClassId)> = specific_candidates
            .iter()
            .filter_map(|qualified| {
                self.class_id_for_name(qualified)
                    .map(|class_id| (qualified.clone(), class_id))
            })
            .collect();
        if specific_matches.len() == 1 {
            return Ok(specific_matches.first().cloned());
        }
        if specific_candidates.len() > 1 || specific_matches.len() > 1 {
            return Err(
                HirError::new(format!("ambiguous call target '{name}' via imports"))
                    .with_span(span)
                    .with_identifier(IDENT_IMPORT_AMBIGUOUS),
            );
        }
        let wildcard_candidates: Vec<String> = imports
            .iter()
            .filter(|import| import.wildcard)
            .map(|import| Self::wildcard_import_candidate(&import.path, name))
            .map(|qualified| Self::qualified_name_string(&qualified))
            .collect();
        let wildcard_matches: Vec<(String, ClassId)> = wildcard_candidates
            .iter()
            .filter_map(|qualified| {
                self.class_id_for_name(qualified)
                    .map(|class_id| (qualified.clone(), class_id))
            })
            .collect();
        if wildcard_matches.len() == 1 {
            return Ok(wildcard_matches.first().cloned());
        }
        let resolvable_wildcard_candidates = wildcard_candidates
            .iter()
            .filter(|candidate| self.known_project_symbols.contains(*candidate))
            .count();
        if wildcard_matches.len() > 1 || resolvable_wildcard_candidates > 1 {
            return Err(HirError::new(format!(
                "ambiguous call target '{name}' via wildcard imports"
            ))
            .with_span(span)
            .with_identifier(IDENT_IMPORT_AMBIGUOUS));
        }
        Ok(None)
    }

    fn resolve_imported_class_name_target(
        &self,
        name: &str,
        span: Span,
    ) -> Result<Option<String>, HirError> {
        let imports = self.scoped_imports();
        let specific_candidates: Vec<String> = imports
            .iter()
            .filter(|import| {
                !import.wildcard && import.path.0.last().map(|part| part.0.as_str()) == Some(name)
            })
            .map(|import| Self::qualified_name_string(&import.path))
            .collect();
        let specific_resolvable: Vec<String> = specific_candidates
            .iter()
            .filter(|qualified| {
                self.class_id_for_name(qualified).is_some()
                    || self.external_class_declaration(qualified).is_some()
                    || self.known_project_symbols.contains(*qualified)
            })
            .cloned()
            .collect();
        if specific_resolvable.len() == 1 {
            return Ok(specific_resolvable.first().cloned());
        }
        if specific_resolvable.len() > 1 {
            return Err(
                HirError::new(format!("ambiguous call target '{name}' via imports"))
                    .with_span(span)
                    .with_identifier(IDENT_IMPORT_AMBIGUOUS),
            );
        }

        let wildcard_candidates: Vec<String> = imports
            .iter()
            .filter(|import| import.wildcard)
            .map(|import| Self::wildcard_import_candidate(&import.path, name))
            .map(|qualified| Self::qualified_name_string(&qualified))
            .collect();
        let wildcard_resolvable: Vec<String> = wildcard_candidates
            .iter()
            .filter(|qualified| {
                self.class_id_for_name(qualified).is_some()
                    || self.external_class_declaration(qualified).is_some()
                    || self.known_project_symbols.contains(*qualified)
            })
            .cloned()
            .collect();
        if wildcard_resolvable.len() == 1 {
            return Ok(wildcard_resolvable.first().cloned());
        }
        if wildcard_resolvable.len() > 1 {
            return Err(HirError::new(format!(
                "ambiguous call target '{name}' via wildcard imports"
            ))
            .with_span(span)
            .with_identifier(IDENT_IMPORT_AMBIGUOUS));
        }
        Ok(None)
    }

    /// The one resolvable explicit (non-wildcard) import whose leaf is `name`.
    /// Ambiguity is left to `resolve_imported_call_target`, which reports it.
    fn explicit_import_call_target(&self, name: &str) -> Option<DefPath> {
        let mut matches = self.scoped_imports().iter().filter(|import| {
            !import.wildcard
                && import.path.0.last().map(|part| part.0.as_str()) == Some(name)
                && self.explicit_candidate_is_resolvable(&import.path)
        });
        let import = matches.next()?;
        matches
            .next()
            .is_none()
            .then(|| def_path_for_import_path(&import.path))
    }

    fn resolve_imported_call_target(
        &self,
        name: &str,
        span: Span,
    ) -> Result<Option<DefPath>, HirError> {
        let imports = self.scoped_imports();
        let specific_matches: Vec<&HirImport> = imports
            .iter()
            .filter(|import| {
                !import.wildcard && import.path.0.last().map(|part| part.0.as_str()) == Some(name)
            })
            .filter(|import| self.explicit_candidate_is_resolvable(&import.path))
            .collect();
        if specific_matches.len() == 1 {
            return Ok(Some(def_path_for_import_path(&specific_matches[0].path)));
        }
        if specific_matches.len() > 1 {
            return Err(
                HirError::new(format!("ambiguous call target '{name}' via imports"))
                    .with_span(span)
                    .with_identifier(IDENT_IMPORT_AMBIGUOUS),
            );
        }
        let wildcard_matches: Vec<QualifiedName> = imports
            .iter()
            .filter(|import| import.wildcard)
            .map(|import| Self::wildcard_import_candidate(&import.path, name))
            .filter(|qualified| self.wildcard_candidate_is_resolvable(qualified))
            .collect();
        if wildcard_matches.len() == 1 {
            return Ok(Some(def_path_for_import_path(&wildcard_matches[0])));
        }
        if wildcard_matches.len() > 1 {
            return Err(HirError::new(format!(
                "ambiguous call target '{name}' via wildcard imports"
            ))
            .with_span(span)
            .with_identifier(IDENT_IMPORT_AMBIGUOUS));
        }
        Ok(None)
    }

    fn resolve_imported_static_property_target(
        &self,
        name: &str,
        span: Span,
    ) -> Result<Option<ClassIdentity>, HirError> {
        let imports = self.scoped_imports();
        let specific_candidates: Vec<ClassIdentity> = imports
            .iter()
            .filter(|import| import.wildcard)
            .filter_map(|import| ClassIdentity::new(Self::qualified_name_string(&import.path)).ok())
            .filter(|qualified_class| {
                self.class_has_public_static_property(qualified_class.display_name(), name)
            })
            .collect();
        if specific_candidates.len() == 1 {
            return Ok(specific_candidates.first().cloned());
        }
        if specific_candidates.len() > 1 {
            return Err(HirError::new(format!(
                "ambiguous static property target '{name}' via wildcard imports"
            ))
            .with_span(span)
            .with_identifier(IDENT_IMPORT_AMBIGUOUS));
        }
        Ok(None)
    }

    fn resolve_function_handle_target(
        &self,
        name: &str,
        span: Span,
    ) -> Result<crate::FunctionHandleTarget, HirError> {
        if let Some(function) = self.resolve_scoped_function_name(name) {
            return Ok(crate::FunctionHandleTarget::Function(function));
        }
        if let Some(function) = self.external_function(name) {
            return Ok(crate::FunctionHandleTarget::ExternalFunction {
                function: *function,
                display_name: name.into(),
            });
        }
        if is_builtin(name) && !self.has_case_distinct_project_target(name) {
            let builtin = runmat_builtins::builtin_id_by_name(name)
                .unwrap_or_else(|| BuiltinId(name.to_string()));
            return Ok(crate::FunctionHandleTarget::Builtin(builtin));
        }
        if self.known_project_symbols.contains(name) {
            return Ok(crate::FunctionHandleTarget::DefPath(
                def_path_for_import_path(&qualified_name(
                    &name.split('.').map(ToString::to_string).collect::<Vec<_>>(),
                )),
            ));
        }
        if let Some((qualified_constructor, _)) =
            self.resolve_imported_constructor_target(name, span)?
        {
            return Ok(crate::FunctionHandleTarget::DefPath(
                def_path_for_import_path(&qualified_name(
                    &qualified_constructor
                        .split('.')
                        .map(ToString::to_string)
                        .collect::<Vec<_>>(),
                )),
            ));
        }
        if name.contains('.') {
            let mut parts = name.split('.');
            if let Some(first) = parts.next() {
                let suffix = parts.collect::<Vec<_>>();
                if !suffix.is_empty() {
                    if let Some(qualified_class) =
                        self.resolve_imported_class_name_target(first, span)?
                    {
                        let resolved_qualified_name =
                            format!("{qualified_class}.{}", suffix.join("."));
                        return Ok(crate::FunctionHandleTarget::DefPath(
                            def_path_for_import_path(&qualified_name(
                                &resolved_qualified_name
                                    .split('.')
                                    .map(ToString::to_string)
                                    .collect::<Vec<_>>(),
                            )),
                        ));
                    }
                }
            }
            return Ok(crate::FunctionHandleTarget::DynamicName(SymbolName(
                name.to_string(),
            )));
        }
        let imports = self.scoped_imports();
        let specific_matches: Vec<&HirImport> = imports
            .iter()
            .filter(|import| {
                !import.wildcard && import.path.0.last().map(|part| part.0.as_str()) == Some(name)
            })
            .filter(|import| self.explicit_candidate_is_resolvable(&import.path))
            .collect();
        if specific_matches.len() > 1 {
            return Err(HirError::new(format!(
                "ambiguous function handle target '{name}' via imports"
            ))
            .with_span(span)
            .with_identifier(IDENT_IMPORT_AMBIGUOUS));
        }
        if let Some(import) = specific_matches.first() {
            return Ok(crate::FunctionHandleTarget::DefPath(
                def_path_for_import_path(&import.path),
            ));
        }
        let wildcard_matches: Vec<QualifiedName> = imports
            .iter()
            .filter(|import| import.wildcard)
            .map(|import| Self::wildcard_import_candidate(&import.path, name))
            .filter(|qualified| self.wildcard_candidate_is_resolvable(qualified))
            .collect();
        if wildcard_matches.len() > 1 {
            return Err(HirError::new(format!(
                "ambiguous function handle target '{name}' via wildcard imports"
            ))
            .with_span(span)
            .with_identifier(IDENT_IMPORT_AMBIGUOUS));
        }
        if let Some(qualified) = wildcard_matches.first().cloned() {
            return Ok(crate::FunctionHandleTarget::DefPath(
                def_path_for_import_path(&qualified),
            ));
        }
        Ok(crate::FunctionHandleTarget::DynamicName(SymbolName(
            name.to_string(),
        )))
    }

    fn unbound_qualified_member_base(&self, expr: &AstExpr) -> Option<String> {
        match expr {
            AstExpr::Ident(name, _) => self.lookup_binding(name).is_none().then(|| name.clone()),
            AstExpr::Member(base, member, _) => self
                .unbound_qualified_member_base(base)
                .map(|prefix| format!("{prefix}.{member}")),
            _ => None,
        }
    }
}

fn validate_semantic_imports(imports: &[HirImport]) -> Result<(), HirError> {
    let mut seen_exact: HashSet<(String, bool)> = HashSet::new();
    for import in imports {
        let path = import
            .path
            .0
            .iter()
            .map(|segment| segment.0.as_str())
            .collect::<Vec<_>>()
            .join(".");
        if !seen_exact.insert((path.clone(), import.wildcard)) {
            return Err(HirError::new(format!(
                "duplicate import '{}{}'",
                path,
                if import.wildcard { ".*" } else { "" }
            ))
            .with_identifier(IDENT_IMPORT_DUPLICATE));
        }
    }

    let mut by_unqualified: HashMap<String, Vec<String>> = HashMap::new();
    for import in imports {
        if import.wildcard {
            continue;
        }
        let segments = &import.path.0;
        let Some(last) = segments.last() else {
            continue;
        };
        let path = segments
            .iter()
            .map(|segment| segment.0.as_str())
            .collect::<Vec<_>>()
            .join(".");
        by_unqualified.entry(last.0.clone()).or_default().push(path);
    }
    for (name, sources) in by_unqualified {
        if sources.len() > 1 {
            return Err(HirError::new(format!(
                "ambiguous import for '{}': {}",
                name,
                sources.join(", ")
            ))
            .with_identifier(IDENT_IMPORT_AMBIGUOUS));
        }
    }
    Ok(())
}

fn def_path_for_import_path(path: &QualifiedName) -> DefPath {
    let package = path
        .0
        .first()
        .map(|segment| segment.0.clone())
        .unwrap_or_default();
    let item_name = path
        .0
        .last()
        .cloned()
        .unwrap_or_else(|| SymbolName(String::new()));
    DefPath {
        package: PackageName(package),
        module: path.clone(),
        item: vec![DefPathSegment::Function(item_name)],
    }
}

// Control flow stays within the surrounding import scope. Nested
// functions and class methods collect their own declarations separately.
fn collect_scope_imports(body: &[AstStmt], imports: &mut Vec<HirImport>) {
    for stmt in body {
        match stmt {
            AstStmt::Import { path, wildcard, .. } => imports.push(HirImport {
                path: qualified_name(path),
                wildcard: *wildcard,
                span: stmt.span(),
            }),
            AstStmt::If {
                then_body,
                elseif_blocks,
                else_body,
                ..
            } => {
                collect_scope_imports(then_body, imports);
                for (_, arm) in elseif_blocks {
                    collect_scope_imports(arm, imports);
                }
                if let Some(arm) = else_body {
                    collect_scope_imports(arm, imports);
                }
            }
            AstStmt::While { body, .. }
            | AstStmt::For { body, .. }
            | AstStmt::ParFor { body, .. }
            | AstStmt::Spmd { body, .. } => collect_scope_imports(body, imports),
            AstStmt::Switch {
                cases, otherwise, ..
            } => {
                for (_, arm) in cases {
                    collect_scope_imports(arm, imports);
                }
                if let Some(arm) = otherwise {
                    collect_scope_imports(arm, imports);
                }
            }
            AstStmt::TryCatch {
                try_body,
                catch_body,
                ..
            } => {
                collect_scope_imports(try_body, imports);
                collect_scope_imports(catch_body, imports);
            }
            _ => {}
        }
    }
}

fn qualified_name(parts: &[String]) -> QualifiedName {
    QualifiedName(parts.iter().cloned().map(SymbolName).collect())
}

fn command_argument(expr: &AstExpr) -> CommandArgument {
    match expr {
        AstExpr::Ident(word, _) | AstExpr::Number(word, _) => {
            CommandArgument::Word(SymbolName(word.clone()))
        }
        AstExpr::ImaginaryNumber(value, _) => CommandArgument::Word(SymbolName(value.clone())),
        AstExpr::IntegerLiteral(value, _) => {
            CommandArgument::Word(SymbolName(value.text().to_string()))
        }
        AstExpr::String(value, _) => CommandArgument::StringLiteral(StringLiteral(value.clone())),
        AstExpr::EndKeyword(_) => CommandArgument::Word(SymbolName("end".to_string())),
        _ => CommandArgument::StringLiteral(StringLiteral(format!("{expr:?}"))),
    }
}

fn syms_argument_text(expr: &AstExpr, allow_word_args: bool) -> Option<(String, Span)> {
    match expr {
        AstExpr::Ident(word, span) if allow_word_args => Some((word.clone(), *span)),
        AstExpr::String(value, span) => Some((unquote_string_literal(value), *span)),
        _ => None,
    }
}

fn unquote_string_literal(value: &str) -> String {
    if value.starts_with('"') && value.ends_with('"') && value.len() >= 2 {
        value[1..value.len() - 1].replace("\"\"", "\"")
    } else if value.starts_with('\'') && value.ends_with('\'') && value.len() >= 2 {
        value[1..value.len() - 1].replace("''", "'")
    } else {
        value.to_string()
    }
}

fn is_syms_assumption_keyword(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "real"
            | "positive"
            | "negative"
            | "integer"
            | "rational"
            | "clear"
            | "finite"
            | "nonzero"
            | "nonnegative"
            | "nonpositive"
            | "complex"
    )
}

fn is_empty_array_expr(expr: &AstExpr) -> bool {
    matches!(expr, AstExpr::Tensor(rows, _) if rows.is_empty() || rows.iter().all(Vec::is_empty))
}

fn lvalue_supports_deletion(lvalue: &runmat_parser::LValue) -> bool {
    matches!(lvalue, runmat_parser::LValue::Index(_, _))
}

fn sequence_target_from_place(place: HirPlace) -> Option<crate::HirSequenceTarget> {
    match place {
        HirPlace::Member(base, member) => Some(crate::HirSequenceTarget::Member { base, member }),
        HirPlace::MemberDynamic(base, member) => {
            Some(crate::HirSequenceTarget::DynamicMember { base, member })
        }
        HirPlace::IndexCell(base, indexing) => {
            Some(crate::HirSequenceTarget::CellContents { base, indexing })
        }
        HirPlace::Binding(_) | HirPlace::Index(_, _) => None,
    }
}

fn static_numeric_literal(expr: &AstExpr) -> Option<f64> {
    match expr {
        AstExpr::Number(value, _) => value.parse().ok(),
        _ => None,
    }
}

fn ast_end_relative_offset(expr: &AstExpr) -> Option<isize> {
    match expr {
        AstExpr::EndKeyword(_) => Some(0),
        AstExpr::Binary(left, BinOp::Add, right, _) => {
            if matches!(&**left, AstExpr::EndKeyword(_)) {
                ast_integer_offset_literal(right)
            } else if matches!(&**right, AstExpr::EndKeyword(_)) {
                ast_integer_offset_literal(left)
            } else {
                None
            }
        }
        AstExpr::Binary(left, BinOp::Sub, right, _)
            if matches!(&**left, AstExpr::EndKeyword(_)) =>
        {
            ast_integer_offset_literal(right).and_then(|offset| offset.checked_neg())
        }
        _ => None,
    }
}

fn ast_integer_offset_literal(expr: &AstExpr) -> Option<isize> {
    let value = static_numeric_literal(expr)?;
    if !value.is_finite() || value.fract() != 0.0 {
        return None;
    }
    if value < isize::MIN as f64 || value > isize::MAX as f64 {
        return None;
    }
    Some(value as isize)
}

fn assignment_index_context(deletion: bool) -> IndexResultContext {
    if deletion {
        IndexResultContext::DeletionTarget
    } else {
        IndexResultContext::AssignmentTarget
    }
}

fn mutation_kind_for_place(place: &HirPlace, deletion: bool) -> PlaceMutationKind {
    if deletion {
        return PlaceMutationKind::Delete;
    }
    match place {
        HirPlace::Binding(_) => PlaceMutationKind::BindOrAssign,
        HirPlace::Index(_, _) => PlaceMutationKind::IndexedAssign,
        HirPlace::IndexCell(_, _) => PlaceMutationKind::CellAssign,
        HirPlace::Member(_, _) | HirPlace::MemberDynamic(_, _) => PlaceMutationKind::MemberAssign,
    }
}

fn creation_policy_for_place(place: &HirPlace, deletion: bool) -> AssignmentCreationPolicy {
    if deletion {
        return AssignmentCreationPolicy::ExistingOnly;
    }
    match place {
        HirPlace::Binding(_) => AssignmentCreationPolicy::CreateBinding,
        HirPlace::Index(_, _) | HirPlace::IndexCell(_, _) => {
            AssignmentCreationPolicy::CreateArrayByIndex
        }
        HirPlace::Member(_, _) | HirPlace::MemberDynamic(_, _) => {
            AssignmentCreationPolicy::CreateStructFieldPath
        }
    }
}

fn parse_member_access_value(
    class_name: &str,
    section: &str,
    raw: &str,
) -> Result<crate::MemberAccess, HirError> {
    if let Some(classes) = access_classes(raw.trim()) {
        return Ok(if classes.is_empty() {
            MemberAccess::Private
        } else {
            MemberAccess::Classes(classes)
        });
    }
    let normalized = raw.trim().trim_matches('\'').to_ascii_lowercase();
    match normalized.as_str() {
        "public" => Ok(crate::MemberAccess::Public),
        "private" => Ok(crate::MemberAccess::Private),
        "protected" => Ok(crate::MemberAccess::Protected),
        other => Err(HirError::new(format!(
            "invalid access value '{other}' in class '{class_name}' {section} (allowed: public, private, protected or a class list)"
        ))
        .with_identifier(IDENT_CLASS_ACCESS_VALUE_INVALID)),
    }
}

fn semantic_attributes(attributes: &[runmat_parser::Attr]) -> Vec<crate::SemanticAttribute> {
    attributes
        .iter()
        .map(|attribute| crate::SemanticAttribute {
            name: attribute.name.clone(),
            value: attribute.value.clone(),
            span: attribute.span,
        })
        .collect()
}

fn event_attributes(
    class_name: &str,
    attrs: &[runmat_parser::Attr],
) -> Result<crate::EventAttributes, HirError> {
    let mut result = crate::EventAttributes::default();
    let mut seen = HashSet::new();
    for attr in attrs {
        let key = attr.name.to_ascii_lowercase();
        if !seen.insert(key.clone()) {
            return Err(HirError::new(format!(
                "duplicate event attribute '{}' in class '{class_name}'",
                attr.name
            ))
            .with_identifier(IDENT_CLASS_EVENT_ATTRIBUTE_INVALID));
        }
        match key.as_str() {
            "hidden" => {
                result.is_hidden = match attr.value.as_deref().map(str::trim) {
                    None | Some("true") => true,
                    Some("false") => false,
                    _ => {
                        return Err(HirError::new(format!(
                            "invalid Hidden value in class '{class_name}' events block"
                        ))
                        .with_identifier(IDENT_CLASS_EVENT_ATTRIBUTE_INVALID))
                    }
                };
            }
            "listenaccess" | "notifyaccess" => {
                let raw = attr.value.as_deref().ok_or_else(|| {
                    HirError::new(format!(
                        "{} requires a value in class '{class_name}' events block",
                        attr.name
                    ))
                    .with_identifier(IDENT_CLASS_EVENT_ATTRIBUTE_INVALID)
                })?;
                let access = parse_event_access_value(class_name, raw)?;
                if key == "listenaccess" {
                    result.listen_access = access;
                } else {
                    result.notify_access = access;
                }
            }
            _ => {
                return Err(HirError::new(format!(
                    "unsupported event attribute '{}' in class '{class_name}'",
                    attr.name
                ))
                .with_identifier(IDENT_CLASS_EVENT_ATTRIBUTE_INVALID))
            }
        }
    }
    Ok(result)
}

fn parse_event_access_value(class_name: &str, raw: &str) -> Result<crate::EventAccess, HirError> {
    let invalid = || {
        HirError::new(format!(
            "invalid event access value '{raw}' in class '{class_name}'"
        ))
        .with_identifier(IDENT_CLASS_EVENT_ATTRIBUTE_INVALID)
    };
    let trimmed = raw.trim().trim_matches('\'');
    if trimmed.eq_ignore_ascii_case("public") {
        return Ok(crate::EventAccess::Public);
    }
    if trimmed.eq_ignore_ascii_case("private") {
        return Ok(crate::EventAccess::Private);
    }
    if trimmed.eq_ignore_ascii_case("protected") {
        return Ok(crate::EventAccess::Protected);
    }
    match access_classes(trimmed).ok_or_else(invalid)? {
        classes if classes.is_empty() => Ok(crate::EventAccess::Private),
        classes => Ok(crate::EventAccess::Classes(classes)),
    }
}

fn access_classes(trimmed: &str) -> Option<Vec<crate::ClassIdentity>> {
    let members = if trimmed.starts_with('{') && trimmed.ends_with('}') {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };
    if members.trim().is_empty() && trimmed.starts_with('{') {
        return Some(Vec::new());
    }
    let mut classes = Vec::new();
    let list = trimmed.starts_with('{');
    for group in members.split(',') {
        if group.trim().is_empty() {
            return None;
        }
        for member in group.split_whitespace() {
            if !list && !classes.is_empty() {
                return None;
            }
            let name = member.trim().strip_prefix('?')?;
            if name.is_empty()
                || !name.split('.').all(|segment| {
                    let mut chars = segment.chars();
                    chars
                        .next()
                        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
                        && chars
                            .all(|character| character.is_ascii_alphanumeric() || character == '_')
                })
            {
                return None;
            }
            let identity = crate::ClassIdentity::new(name).ok()?;
            if classes.contains(&identity) {
                return None;
            }
            classes.push(identity);
        }
    }
    Some(classes)
}

fn property_attributes(
    class_name: &str,
    attrs: &[runmat_parser::Attr],
) -> Result<crate::PropertyAttributes, HirError> {
    let mut result = crate::PropertyAttributes::default();
    let mut has_static = false;
    let mut has_constant = false;
    let mut has_dependent = false;
    for attr in attrs {
        if attr.name.eq_ignore_ascii_case("Static") {
            result.is_static = true;
            has_static = true;
        } else if attr.name.eq_ignore_ascii_case("Constant") {
            result.is_constant = true;
            has_constant = true;
        } else if attr.name.eq_ignore_ascii_case("Dependent") {
            result.is_dependent = true;
            has_dependent = true;
        } else if attr.name.eq_ignore_ascii_case("GetObservable") {
            result.events.get_observable = attr.value.as_deref().map(str::trim) != Some("false");
        } else if attr.name.eq_ignore_ascii_case("SetObservable") {
            result.events.set_observable = attr.value.as_deref().map(str::trim) != Some("false");
        } else if attr.name.eq_ignore_ascii_case("AbortSet") {
            result.events.abort_set = attr.value.as_deref().map(str::trim) != Some("false");
        } else if attr.name.eq_ignore_ascii_case("Transient") {
            result.is_transient = true;
        } else if attr.name.eq_ignore_ascii_case("Hidden") {
            result.is_hidden = attr.value.as_deref().map(str::trim) != Some("false");
        } else if attr.name.eq_ignore_ascii_case("Access") {
            let raw = attr.value.as_deref().ok_or_else(|| {
                HirError::new(format!(
                    "Access requires value in class '{class_name}' properties block",
                ))
            })?;
            let access = parse_member_access_value(class_name, "properties", raw)?;
            result.access = access.clone();
            result.get_access = access.clone();
            result.set_access = access;
        } else if attr.name.eq_ignore_ascii_case("GetAccess") {
            let raw = attr.value.as_deref().ok_or_else(|| {
                HirError::new(format!(
                    "GetAccess requires value in class '{class_name}' properties block",
                ))
            })?;
            let access = parse_member_access_value(class_name, "properties", raw)?;
            result.get_access = access;
        } else if attr.name.eq_ignore_ascii_case("SetAccess") {
            let raw = attr.value.as_deref().ok_or_else(|| {
                HirError::new(format!(
                    "SetAccess requires value in class '{class_name}' properties block",
                ))
            })?;
            result.set_access = if raw
                .trim()
                .trim_matches('\'')
                .eq_ignore_ascii_case("immutable")
            {
                MemberAccess::Immutable
            } else {
                parse_member_access_value(class_name, "properties", raw)?
            };
        }
    }
    if has_static && has_dependent {
        return Err(HirError::new(format!(
            "class '{class_name}' properties: attributes 'Static' and 'Dependent' cannot be combined"
        ))
        .with_identifier(IDENT_CLASS_PROPERTY_ATTRIBUTE_CONFLICT));
    }
    if has_constant && has_dependent {
        return Err(HirError::new(format!(
            "class '{class_name}' properties: attributes 'Constant' and 'Dependent' cannot be combined"
        ))
        .with_identifier(IDENT_CLASS_PROPERTY_ATTRIBUTE_CONFLICT));
    }
    if has_constant {
        result.is_static = true;
    }
    Ok(result)
}

fn method_attributes(
    class_name: &str,
    attrs: &[runmat_parser::Attr],
) -> Result<crate::MethodAttributes, HirError> {
    let mut result = crate::MethodAttributes::default();
    let mut has_abstract = false;
    let mut has_sealed = false;
    for attr in attrs {
        if attr.name.eq_ignore_ascii_case("Access") {
            let raw = attr.value.as_deref().ok_or_else(|| {
                HirError::new(format!(
                    "Access requires value in class '{class_name}' methods block",
                ))
            })?;
            let access = parse_member_access_value(class_name, "methods", raw)?;
            result.access = access;
        } else if attr.name.eq_ignore_ascii_case("Hidden") {
            result.is_hidden = attr.value.as_deref().map(str::trim) != Some("false");
        } else if attr.name.eq_ignore_ascii_case("Abstract") {
            result.is_abstract = true;
            has_abstract = true;
        } else if attr.name.eq_ignore_ascii_case("Sealed") {
            result.is_sealed = true;
            has_sealed = true;
        }
    }
    if has_abstract && has_sealed {
        return Err(HirError::new(format!(
            "class '{class_name}' methods: attributes 'Abstract' and 'Sealed' cannot be combined"
        ))
        .with_identifier(IDENT_CLASS_METHOD_ATTRIBUTE_CONFLICT));
    }
    Ok(result)
}

fn is_builtin(name: &str) -> bool {
    if matches!(
        name,
        NARGIN_BUILTIN_NAME | NARGOUT_BUILTIN_NAME | "exit" | "quit"
    ) {
        return true;
    }
    runmat_builtins::builtin_name_is_known(name)
        || runmat_builtins::builtin_semantics_for_name(name).is_some()
}

fn unary_op(op: UnOp) -> OperatorKind {
    match op {
        UnOp::Plus => OperatorKind::UnaryPlus,
        UnOp::Minus => OperatorKind::UnaryMinus,
        UnOp::Not => OperatorKind::Not,
        UnOp::Transpose => OperatorKind::ConjugateTranspose,
        UnOp::NonConjugateTranspose => OperatorKind::Transpose,
    }
}

fn binary_op(op: BinOp) -> OperatorKind {
    match op {
        BinOp::Add => OperatorKind::Add,
        BinOp::Sub => OperatorKind::Subtract,
        BinOp::Mul => OperatorKind::MatrixMultiply,
        BinOp::RightDiv => OperatorKind::Mrdivide,
        BinOp::Pow => OperatorKind::MatrixPower,
        BinOp::LeftDiv => OperatorKind::Mldivide,
        BinOp::Colon => OperatorKind::Add,
        BinOp::ElemMul => OperatorKind::ElementwiseMultiply,
        BinOp::ElemDiv => OperatorKind::ElementwiseDivide,
        BinOp::ElemPow => OperatorKind::ElementwisePower,
        BinOp::ElemLeftDiv => OperatorKind::ElementwiseLeftDivide,
        BinOp::AndAnd => OperatorKind::ShortCircuitAnd,
        BinOp::OrOr => OperatorKind::ShortCircuitOr,
        BinOp::BitAnd => OperatorKind::ElementwiseAnd,
        BinOp::BitOr => OperatorKind::ElementwiseOr,
        BinOp::Equal => OperatorKind::Equal,
        BinOp::NotEqual => OperatorKind::NotEqual,
        BinOp::Less => OperatorKind::Less,
        BinOp::LessEqual => OperatorKind::LessEqual,
        BinOp::Greater => OperatorKind::Greater,
        BinOp::GreaterEqual => OperatorKind::GreaterEqual,
    }
}

/// The builtin an `import … from "…"` line calls: `__runmat_import_from(from)` gives the whole
/// file, `__runmat_import_from(from, name, …)` one value per name.
pub const IMPORT_FROM_BUILTIN: &str = "__runmat_import_from";

/// `import * as arm from "arm.part"` as `arm = __runmat_import_from("arm.part")`, and
/// `import { a, b as c } from "m.module"` as `[a, c] = __runmat_import_from("m.module", "a", "b")`.
/// The statement is never displayed.
fn import_from_assignment(
    from: &str,
    names: &runmat_parser::ImportFromNames,
    span: runmat_parser::Span,
) -> AstStmt {
    let text = |t: &str| AstExpr::String(format!("\"{}\"", t.replace('"', "\"\"")), span);
    let mut args = vec![text(from)];
    match names {
        runmat_parser::ImportFromNames::Namespace { alias, .. } => {
            let call = AstExpr::FuncCall(IMPORT_FROM_BUILTIN.to_string(), args, span);
            AstStmt::Assign(alias.clone(), call, true, span)
        }
        runmat_parser::ImportFromNames::Named(list) => {
            args.extend(list.iter().map(|n| text(&n.name)));
            let call = AstExpr::FuncCall(IMPORT_FROM_BUILTIN.to_string(), args, span);
            if let [only] = list.as_slice() {
                return AstStmt::Assign(only.local().to_string(), call, true, span);
            }
            let targets = list
                .iter()
                .map(|n| {
                    runmat_parser::MultiAssignTarget::LValue(runmat_parser::LValue::Var(
                        n.local().to_string(),
                    ))
                })
                .collect();
            AstStmt::MultiAssign(targets, call, true, span)
        }
    }
}
