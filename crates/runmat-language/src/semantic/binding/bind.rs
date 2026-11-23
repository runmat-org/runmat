use super::{
    uses::collect_symbol_uses, BoundFeaProgram, BoundFeaSymbol, FeaSymbolKey, FeaSymbolKind,
    FeaSymbolOrigin,
};
use crate::{
    resolve_logical_path, FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase, FeaModuleGraph,
    FeaRelatedDiagnostic, FunctionRequest, LogicalSourcePath, RunMatFunctionSource, SourceSymbol,
};
use crate::{FeaDeclarationKind, FeaImport, FeaImportName, FeaModuleItem, FunctionFacts};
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
                    symbol.key.name == imported.name.text
                        && symbol.origin != FeaSymbolOrigin::Function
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
