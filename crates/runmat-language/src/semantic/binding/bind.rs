use super::{
    uses::collect_symbol_uses, BoundFeaProgram, BoundFeaSymbol, FeaSymbolKey, FeaSymbolKind,
    FeaSymbolOrigin,
};
use crate::semantic::workspace_path::stem_name;
use crate::{
    geometry_member, FeaDeclarationKind, FeaExpression, FeaExpressionKind, FeaImport,
    FeaImportName, FeaModuleItem, FeaStatementKind, FunctionFacts,
};
use crate::{
    resolve_logical_path, FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase, FeaModuleGraph,
    FeaRelatedDiagnostic, FunctionRequest, LogicalSourcePath, RunMatFunctionSource, SourceSymbol,
};
use runmat_types::Span;
use std::collections::{BTreeMap, BTreeSet};

pub fn bind_program<H>(host: &H, graph: FeaModuleGraph) -> BoundFeaProgram
where
    H: RunMatFunctionSource + ?Sized,
{
    let mut symbols = BTreeMap::<LogicalSourcePath, BTreeMap<FeaSymbolKey, BoundFeaSymbol>>::new();
    let mut functions = BTreeMap::new();
    let mut diagnostics = Vec::new();

    for (path, module) in &graph.modules {
        let Some(syntax) = &module.syntax else {
            continue;
        };
        for item in &syntax.items {
            let FeaModuleItem::Declaration(declaration) = item else {
                continue;
            };
            let key = FeaSymbolKey {
                kind: declaration_kind(declaration.kind),
                name: declaration.name.text.clone(),
            };
            if declaration.kind == FeaDeclarationKind::Material
                && declaration.material_source.is_none()
            {
                diagnostics.push(material_declaration_error(path, &declaration.name));
            }
            insert_symbol(
                &mut symbols,
                &mut diagnostics,
                BoundFeaSymbol {
                    key,
                    module: path.clone(),
                    span: declaration.name.span,
                    origin: FeaSymbolOrigin::Local,
                },
            );
        }
    }

    // A module's imports bind after the imports of the modules it reads, so a name a file
    // imports can be imported from it in turn.
    for path in import_order(&graph) {
        let Some(syntax) = graph
            .modules
            .get(&path)
            .and_then(|module| module.syntax.as_ref())
        else {
            continue;
        };
        for item in &syntax.items {
            let FeaModuleItem::Import(import) = item else {
                continue;
            };
            let target_path = match resolve_logical_path(&graph.source_root, &path, &import.source)
            {
                Ok(target) => target,
                Err(_) => continue,
            };
            for imported in &import.names {
                if import.imports_functions() {
                    bind_function(
                        host,
                        &path,
                        &target_path,
                        import,
                        imported,
                        &mut symbols,
                        &mut functions,
                        &mut diagnostics,
                    );
                } else if import.imports_designs() {
                    bind_design(
                        &graph,
                        &path,
                        &target_path,
                        import,
                        imported,
                        &mut symbols,
                        &mut diagnostics,
                    );
                } else if import.imports_modules() {
                    if graph.shared.contains_key(&target_path) {
                        bind_module(
                            &graph,
                            &path,
                            &target_path,
                            import,
                            imported,
                            &mut symbols,
                            &mut diagnostics,
                        );
                    }
                } else if graph.modules.contains_key(&target_path) {
                    bind_declarations(
                        &path,
                        &target_path,
                        imported,
                        &mut symbols,
                        &mut diagnostics,
                    );
                }
            }
        }
    }

    check_geometry_files(&graph, &symbols, &mut diagnostics);
    let symbol_uses = collect_symbol_uses(&graph, &symbols, &functions);
    BoundFeaProgram {
        graph,
        symbols,
        functions,
        symbol_uses,
        diagnostics,
    }
}

/// Modules in an order where each comes after the modules it imports from.
fn import_order(graph: &FeaModuleGraph) -> Vec<LogicalSourcePath> {
    fn visit(
        path: &LogicalSourcePath,
        graph: &FeaModuleGraph,
        seen: &mut BTreeSet<LogicalSourcePath>,
        order: &mut Vec<LogicalSourcePath>,
    ) {
        if !seen.insert(path.clone()) {
            return;
        }
        for edge in graph.edges.iter().filter(|edge| &edge.source == path) {
            visit(&edge.target, graph, seen, order);
        }
        order.push(path.clone());
    }
    let mut seen = BTreeSet::new();
    let mut order = Vec::new();
    for path in graph.modules.keys() {
        visit(path, graph, &mut seen, &mut order);
    }
    order.retain(|path| graph.modules.contains_key(path));
    order
}

/// One name of a `.fea` import: every top-level declaration of that name in the target, each
/// in its own namespace and under the local name.
fn bind_declarations(
    path: &LogicalSourcePath,
    target_path: &LogicalSourcePath,
    imported: &FeaImportName,
    symbols: &mut BTreeMap<LogicalSourcePath, BTreeMap<FeaSymbolKey, BoundFeaSymbol>>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    let targets = symbols
        .get(target_path)
        .map(|module_symbols| {
            module_symbols
                .values()
                .filter(|symbol| {
                    // A function or design import binds its name in the importing module
                    // only; another module imports the function or design itself.
                    symbol.key.name == imported.name.text
                        && symbol.origin != FeaSymbolOrigin::Function
                        && symbol.key.kind != FeaSymbolKind::Design
                })
                .map(|symbol| match &symbol.origin {
                    FeaSymbolOrigin::Import {
                        target_module,
                        target,
                    } => (target_module.clone(), target.clone()),
                    _ => (target_path.clone(), symbol.key.clone()),
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if targets.is_empty() {
        diagnostics.push(FeaDiagnostic::error(
            "fea.binding.missing_export",
            format!(
                "module `{target_path}` does not declare `{}`",
                imported.name.text
            ),
            FeaDiagnosticPhase::Binding,
            Some(location(path, imported.name.span)),
        ));
        return;
    }
    for (target_module, target) in targets {
        insert_symbol(
            symbols,
            diagnostics,
            BoundFeaSymbol {
                key: FeaSymbolKey {
                    kind: target.kind,
                    name: imported.local().text.clone(),
                },
                module: path.clone(),
                span: imported.local().span,
                origin: FeaSymbolOrigin::Import {
                    target_module,
                    target,
                },
            },
        );
    }
}

/// One name of a `.m` import: the RunMat function the host resolves, under the local name.
#[allow(clippy::too_many_arguments)]
fn bind_function<H>(
    host: &H,
    path: &LogicalSourcePath,
    target_path: &LogicalSourcePath,
    import: &FeaImport,
    imported: &FeaImportName,
    symbols: &mut BTreeMap<LogicalSourcePath, BTreeMap<FeaSymbolKey, BoundFeaSymbol>>,
    functions: &mut BTreeMap<(LogicalSourcePath, String), FunctionFacts>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) where
    H: RunMatFunctionSource + ?Sized,
{
    let Ok(symbol) = SourceSymbol::new(imported.name.text.clone()) else {
        return;
    };
    let local = imported.local();
    if crate::fea_words().contains(&local.text) {
        diagnostics.push(FeaDiagnostic::error(
            "fea.binding.function_word",
            format!(
                "`{name}` is a `.fea` word: import the function under another name, as in `import {{ {original} as {name}_fn }} from \"{source}\"`",
                name = local.text,
                original = imported.name.text,
                source = import.source,
            ),
            FeaDiagnosticPhase::Binding,
            Some(location(path, local.span)),
        ));
        return;
    }
    match host.resolve(&FunctionRequest {
        module_path: target_path.clone(),
        symbol: symbol.clone(),
    }) {
        Ok(facts) if &facts.module_path == target_path && facts.symbol == symbol => {
            functions.insert((path.clone(), local.text.clone()), facts);
            insert_symbol(
                symbols,
                diagnostics,
                BoundFeaSymbol {
                    key: FeaSymbolKey {
                        kind: FeaSymbolKind::Function,
                        name: local.text.clone(),
                    },
                    module: path.clone(),
                    span: local.span,
                    origin: FeaSymbolOrigin::Function,
                },
            );
        }
        Ok(facts) => diagnostics.push(FeaDiagnostic::error(
            "fea.binding.function_identity_mismatch",
            format!(
                "function resolver returned `{}::{}` for requested `{target_path}::{symbol}`",
                facts.module_path, facts.symbol
            ),
            FeaDiagnosticPhase::Binding,
            Some(location(path, import.span)),
        )),
        Err(error) => {
            let mut diagnostic = FeaDiagnostic::error(
                error.code,
                error.message,
                FeaDiagnosticPhase::Binding,
                Some(location(path, import.span)),
            );
            diagnostic.availability = error.availability;
            diagnostics.push(diagnostic);
        }
    }
}

/// One name of a `.part` or `.assembly` import: the design that file declares, under the local
/// name. The listed name must be the one the file declares.
fn bind_design(
    graph: &FeaModuleGraph,
    path: &LogicalSourcePath,
    target_path: &LogicalSourcePath,
    import: &FeaImport,
    imported: &FeaImportName,
    symbols: &mut BTreeMap<LogicalSourcePath, BTreeMap<FeaSymbolKey, BoundFeaSymbol>>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    if let Some(declared) = graph
        .designs
        .get(target_path)
        .and_then(|design| design.declared_name())
    {
        if declared != imported.name.text {
            let listed = match &imported.alias {
                Some(alias) => format!("{declared} as {}", alias.text),
                None => declared.to_string(),
            };
            diagnostics.push(FeaDiagnostic::error(
                "fea.binding.design_name_mismatch",
                format!(
                    "`{}` declares {} `{declared}`, not `{}`: write `import {{ {listed} }} from \"{}\"`",
                    import.source,
                    design_kind_word(&import.source),
                    imported.name.text,
                    import.source,
                ),
                FeaDiagnosticPhase::Binding,
                Some(location(path, imported.name.span)),
            ));
            return;
        }
    }
    let local = imported.local();
    insert_symbol(
        symbols,
        diagnostics,
        BoundFeaSymbol {
            key: FeaSymbolKey {
                kind: FeaSymbolKind::Design,
                name: local.text.clone(),
            },
            module: path.clone(),
            span: local.span,
            origin: FeaSymbolOrigin::Import {
                target_module: target_path.clone(),
                target: FeaSymbolKey {
                    kind: FeaSymbolKind::Design,
                    name: imported.name.text.clone(),
                },
            },
        },
    );
}

/// One name of a `.module` import: the material the module exports under that name, followed
/// through re-exports by the shared resolver, bound under the local name and pointing at the
/// module that declares it.
fn bind_module(
    graph: &FeaModuleGraph,
    path: &LogicalSourcePath,
    target_path: &LogicalSourcePath,
    import: &FeaImport,
    imported: &FeaImportName,
    symbols: &mut BTreeMap<LogicalSourcePath, BTreeMap<FeaSymbolKey, BoundFeaSymbol>>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    let files = graph.shared_files();
    let name = &imported.name.text;
    let mut error = |code: &str, message: String| {
        diagnostics.push(FeaDiagnostic::error(
            code,
            message,
            FeaDiagnosticPhase::Binding,
            Some(location(path, imported.name.span)),
        ));
    };
    let found = match crate::shared::resolve::exported(&files, target_path.as_str(), name) {
        Ok(found) => found,
        Err(message) => {
            error("fea.binding.module_import", message);
            return;
        }
    };
    if found.kind() != Some(crate::shared::SharedKind::Material) {
        let what = match found.kind() {
            Some(kind) => format!(
                "{} {}",
                if kind.word().starts_with(['a', 'e', 'i', 'o', 'u']) {
                    "an"
                } else {
                    "a"
                },
                kind.word()
            ),
            None => "a circuit library entry".to_string(),
        };
        error(
            "fea.binding.module_kind",
            format!(
                "`{name}` in `{}` is {what}, not a material: a study imports materials from a `.module`",
                import.source
            ),
        );
        return;
    }
    let Ok(target_module) = LogicalSourcePath::new(found.file.clone()) else {
        return;
    };
    let local = imported.local();
    insert_symbol(
        symbols,
        diagnostics,
        BoundFeaSymbol {
            key: FeaSymbolKey {
                kind: FeaSymbolKind::Material,
                name: local.text.clone(),
            },
            module: path.clone(),
            span: local.span,
            origin: FeaSymbolOrigin::Import {
                target_module,
                target: FeaSymbolKey {
                    kind: FeaSymbolKind::Material,
                    name: found.name,
                },
            },
        },
    );
}

/// A material written in a `.fea` file. Materials live in `.module` files from 0.7.4; only a
/// material read from the study's CAD file (`material x from geometry.g.cad_material(…)`)
/// stays in the study, because it names the study's geometry.
fn material_declaration_error(
    path: &LogicalSourcePath,
    declared: &crate::FeaName,
) -> FeaDiagnostic {
    let name = &declared.text;
    FeaDiagnostic::error(
        "fea.binding.material_declaration",
        format!(
            "a study imports its materials: move `material {name}` to a `.module` file, written `material {name} = {{ … }}`, and import it with `import {{ {name} }} from \"./materials.module\"`"
        ),
        FeaDiagnosticPhase::Binding,
        Some(location(path, declared.span)),
    )
}

/// `part` or `assembly`, by the design file's extension.
fn design_kind_word(path: &str) -> &'static str {
    match crate::Dialect::for_path(path) {
        Some(crate::Dialect::Assembly) => "assembly",
        _ => "part",
    }
}

/// The source-file fields of each geometry: `design = <name>` names a design the module
/// imports, takes no `file` and no `units`, and a `file =` path to a part or assembly is
/// refused with the import and field to write.
fn check_geometry_files(
    graph: &FeaModuleGraph,
    symbols: &BTreeMap<LogicalSourcePath, BTreeMap<FeaSymbolKey, BoundFeaSymbol>>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    for (path, module) in &graph.modules {
        let Some(syntax) = &module.syntax else {
            continue;
        };
        for item in &syntax.items {
            let FeaModuleItem::Declaration(declaration) = item else {
                continue;
            };
            if declaration.kind != FeaDeclarationKind::Geometry {
                continue;
            }
            let mut error = |code: &str, message: String, span: Span| {
                diagnostics.push(FeaDiagnostic::error(
                    code,
                    message,
                    FeaDiagnosticPhase::Binding,
                    Some(location(path, span)),
                ));
            };
            let file = geometry_member(declaration, "file");
            let Some(design) = geometry_member(declaration, "design") else {
                if let Some(FeaExpression {
                    kind: FeaExpressionKind::String(relative),
                    span,
                }) = file
                {
                    if crate::is_design_source(relative) {
                        let name = resolve_logical_path(&graph.source_root, path, relative)
                            .ok()
                            .and_then(|target| graph.designs.get(&target))
                            .and_then(|design| design.declared_name())
                            .map(str::to_string)
                            .unwrap_or_else(|| stem_name(relative));
                        error(
                            "fea.binding.design_file",
                            format!(
                                "write `import {{ {name} }} from \"{relative}\"` and `design = {name}` in place of `file = \"{relative}\"`"
                            ),
                            *span,
                        );
                    }
                }
                continue;
            };
            match &design.kind {
                FeaExpressionKind::Reference(reference) if reference.segments.len() == 1 => {
                    let name = &reference.segments[0].text;
                    let module_symbols = symbols.get(path);
                    let key = FeaSymbolKey {
                        kind: FeaSymbolKind::Design,
                        name: name.clone(),
                    };
                    if module_symbols.is_some_and(|symbols| symbols.contains_key(&key)) {
                        // A design import binds the name.
                    } else if let Some(other) = module_symbols
                        .and_then(|symbols| symbols.keys().find(|key| &key.name == name))
                    {
                        let what = if other.kind == FeaSymbolKind::Function {
                            "an imported function".to_string()
                        } else {
                            format!("a {} declaration", other.kind.namespace())
                        };
                        error(
                            "fea.binding.unknown_design",
                            format!(
                                "`{name}` is {what}, not a design: `design` names a part or assembly imported from a `.part` or `.assembly` file"
                            ),
                            design.span,
                        );
                    } else {
                        error(
                            "fea.binding.unknown_design",
                            format!(
                                "unknown design `{name}`: import the part or assembly that declares it, as in `import {{ {name} }} from \"./{name}.part\"`"
                            ),
                            design.span,
                        );
                    }
                }
                FeaExpressionKind::String(relative) if crate::is_design_source(relative) => {
                    let name = stem_name(relative);
                    error(
                        "fea.binding.design_value",
                        format!(
                            "write `import {{ {name} }} from \"{relative}\"` and `design = {name}` in place of `design = \"{relative}\"`: `design` takes the name of an imported part or assembly"
                        ),
                        design.span,
                    );
                }
                _ => error(
                    "fea.binding.design_value",
                    "`design` takes the name of a part or assembly imported from a `.part` or `.assembly` file; a STEP, IGES or BREP file is read with `file = \"…\"`".to_string(),
                    design.span,
                ),
            }
            if let Some(file) = file {
                error(
                    "fea.binding.design_and_file",
                    format!(
                        "geometry `{}` names both `design` and `file`: write `design` for a RunMat part or assembly, or `file` for a STEP, IGES or BREP file",
                        declaration.name.text
                    ),
                    file.span,
                );
            }
            for statement in &declaration.body.statements {
                if matches!(&statement.kind, FeaStatementKind::Assignment { target, .. }
                    if target.segments.len() == 1 && target.segments[0].text == "units")
                {
                    error(
                        "fea.binding.design_units",
                        format!(
                            "remove `units` from geometry `{}`: a part or assembly carries its own units",
                            declaration.name.text
                        ),
                        statement.span,
                    );
                }
            }
        }
    }
}

fn insert_symbol(
    symbols: &mut BTreeMap<LogicalSourcePath, BTreeMap<FeaSymbolKey, BoundFeaSymbol>>,
    diagnostics: &mut Vec<FeaDiagnostic>,
    symbol: BoundFeaSymbol,
) {
    let module_symbols = symbols.entry(symbol.module.clone()).or_default();
    if let Some(existing) = module_symbols.get(&symbol.key) {
        diagnostics.push(
            FeaDiagnostic::error(
                "fea.binding.duplicate_symbol",
                format!(
                    "duplicate {} `{}`",
                    symbol_kind_name(symbol.key.kind),
                    symbol.key.name
                ),
                FeaDiagnosticPhase::Binding,
                Some(location(&symbol.module, symbol.span)),
            )
            .with_related(FeaRelatedDiagnostic {
                message: "first declaration is here".to_string(),
                location: location(&existing.module, existing.span),
            }),
        );
        return;
    }
    module_symbols.insert(symbol.key.clone(), symbol);
}

fn declaration_kind(kind: FeaDeclarationKind) -> FeaSymbolKind {
    match kind {
        FeaDeclarationKind::Geometry => FeaSymbolKind::Geometry,
        FeaDeclarationKind::Mesh => FeaSymbolKind::Mesh,
        FeaDeclarationKind::Material => FeaSymbolKind::Material,
        FeaDeclarationKind::Model => FeaSymbolKind::Model,
        FeaDeclarationKind::Study => FeaSymbolKind::Study,
        FeaDeclarationKind::Sweep => FeaSymbolKind::Sweep,
        FeaDeclarationKind::Execution => FeaSymbolKind::Execution,
        FeaDeclarationKind::Table => FeaSymbolKind::Table,
    }
}

fn symbol_kind_name(kind: FeaSymbolKind) -> &'static str {
    kind.namespace()
}

fn location(path: &LogicalSourcePath, span: Span) -> FeaDiagnosticLocation {
    FeaDiagnosticLocation {
        path: path.clone(),
        span,
    }
}
