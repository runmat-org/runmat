mod imported;
mod module;

use super::{CheckedFeaDeclaration, CheckedGeometryInspection};
use crate::{
    BoundFeaProgram, FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase, FeaSymbolKey,
    FeaSymbolKind, FeaSymbolOrigin, LogicalSourcePath,
};
use runmat_analysis_core::{validate_material_definitions, MaterialModel};
use runmat_language::shared::resolve;
use std::collections::{BTreeMap, BTreeSet};

/// The materials a program uses: each material a study imports from a `.module`, keyed by the
/// module that declares it, and each material a study reads from its CAD file. A `material`
/// written with properties in a `.fea` file is refused by the binder and lowers to nothing.
pub fn lower_materials(
    bound: &BoundFeaProgram,
    declarations: &BTreeMap<(LogicalSourcePath, FeaSymbolKey), CheckedFeaDeclaration>,
    inspections: &BTreeMap<(LogicalSourcePath, String), CheckedGeometryInspection>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> BTreeMap<(LogicalSourcePath, FeaSymbolKey), MaterialModel> {
    let mut result = BTreeMap::new();
    for (identity, declaration) in declarations {
        if identity.1.kind != FeaSymbolKind::Material || declaration.material_source.is_none() {
            continue;
        }
        let initial_errors = diagnostics.len();
        let material = imported::lower(bound, declaration, inspections, diagnostics);
        if diagnostics.len() == initial_errors {
            let Some(material) = material else {
                continue;
            };
            if let Err(validation) = validate_material_definitions(std::slice::from_ref(&material))
            {
                error(declaration, validation.to_string(), diagnostics);
            } else {
                result.insert(identity.clone(), material);
            }
        }
    }
    lower_module_materials(bound, diagnostics, &mut result);
    result
}

/// Each material a `.module` import binds, resolved once per declaring module and name through
/// the shared resolver, so `extends`, `private` and re-exports behave as in a design.
fn lower_module_materials(
    bound: &BoundFeaProgram,
    diagnostics: &mut Vec<FeaDiagnostic>,
    result: &mut BTreeMap<(LogicalSourcePath, FeaSymbolKey), MaterialModel>,
) {
    let files = bound.graph.shared_files();
    let mut seen = BTreeSet::new();
    for symbol in bound.symbols.values().flat_map(BTreeMap::values) {
        let FeaSymbolOrigin::Import {
            target_module,
            target,
        } = &symbol.origin
        else {
            continue;
        };
        if target.kind != FeaSymbolKind::Material
            || !bound.graph.shared.contains_key(target_module)
            || !seen.insert((target_module.clone(), target.clone()))
        {
            continue;
        }
        // A module with errors has reported them where they are; its materials are not lowered.
        if bound.graph.diagnostics.iter().any(|diagnostic| {
            diagnostic.severity == crate::FeaDiagnosticSeverity::Error
                && diagnostic
                    .location
                    .as_ref()
                    .is_some_and(|location| &location.path == target_module)
        }) {
            continue;
        }
        let location = declared_at(bound, target_module, &target.name).unwrap_or_else(|| {
            FeaDiagnosticLocation {
                path: symbol.module.clone(),
                span: symbol.span,
            }
        });
        let material = match resolve::material(&files, target_module.as_str(), &target.name) {
            Ok(material) => material,
            Err(message) => {
                diagnostics.push(FeaDiagnostic::error(
                    "fea.semantic.material",
                    message,
                    FeaDiagnosticPhase::Lowering,
                    Some(location),
                ));
                continue;
            }
        };
        let Some(model) = module::lower(&material, &location, diagnostics) else {
            continue;
        };
        if let Err(validation) = validate_material_definitions(std::slice::from_ref(&model)) {
            diagnostics.push(FeaDiagnostic::error(
                "fea.semantic.material",
                validation.to_string(),
                FeaDiagnosticPhase::Lowering,
                Some(location),
            ));
            continue;
        }
        result.insert((target_module.clone(), target.clone()), model);
    }
}

/// The declaration of material `name` in `.module` file `path` of the program's graph.
pub fn module_material_declaration(
    bound: &BoundFeaProgram,
    path: &LogicalSourcePath,
    name: &str,
) -> Option<runmat_language::shared::SharedDecl> {
    let text = String::from_utf8(bound.graph.shared.get(path)?.source.clone()).ok()?;
    runmat_language::shared::read_module(&text)
        .declaration(name)
        .cloned()
}

/// Where module `path` declares material `name`: the span of its name.
fn declared_at(
    bound: &BoundFeaProgram,
    path: &LogicalSourcePath,
    name: &str,
) -> Option<FeaDiagnosticLocation> {
    Some(FeaDiagnosticLocation {
        path: path.clone(),
        span: module_material_declaration(bound, path, name)?.name_span,
    })
}

fn error(
    declaration: &CheckedFeaDeclaration,
    message: impl Into<String>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    diagnostics.push(FeaDiagnostic::error(
        "fea.semantic.material",
        message,
        FeaDiagnosticPhase::Lowering,
        Some(FeaDiagnosticLocation {
            path: declaration.module.clone(),
            span: declaration.span,
        }),
    ));
}
