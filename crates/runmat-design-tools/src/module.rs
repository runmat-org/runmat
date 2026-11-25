//! `.module` files: shared declarations ([`runmat_language::shared`]) and circuit library
//! entries ([`runmat_circuit`]) in one file. The circuit tools read the library entries; this
//! file reads, checks and prints the rest.

use crate::Files;
use runmat_language::document::print_imports;
use runmat_language::semantic::workspace_path::resolve_path;
use runmat_language::shared::{self, resolve, SharedKind};
use runmat_language::FeaSyntaxDiagnostic;

/// The files a module needs: the modules its imports and re-exports name, and its circuit
/// library dependencies.
pub fn dependencies(path: &str, text: &str) -> Vec<String> {
    let module = shared::read_module(text);
    let mut out: Vec<String> = module
        .imports
        .iter()
        .chain(&module.reexports)
        .map(|u| resolve_path(path, &u.from))
        .collect();
    for d in runmat_circuit::runtime::dependencies(path, text) {
        if !out.contains(&d) {
            out.push(d);
        }
    }
    out.sort();
    out.dedup();
    out
}

/// The shape errors of a module's shared declarations, and each import, re-export or
/// `extends` that names nothing a module exports.
pub fn diagnostics(path: &str, text: &str, files: &Files) -> Vec<FeaSyntaxDiagnostic> {
    let module = shared::read_module(text);
    let mut out: Vec<FeaSyntaxDiagnostic> = module
        .diagnostics
        .iter()
        .filter(|d| d.stable_code().starts_with("lang.module."))
        .cloned()
        .collect();
    let mut with_self = files.clone();
    with_self.insert(path.to_string(), text.to_string());
    for item in module.imports.iter().chain(&module.reexports) {
        let Some(Err(message)) = resolve::import_target(&with_self, path, item) else {
            continue;
        };
        // A circuit library import from a `.circuit` file is the circuit reader's.
        out.push(FeaSyntaxDiagnostic::coded(
            "lang.import.unresolved",
            item.span,
            message,
        ));
    }
    if out.is_empty() {
        for decl in module
            .declarations
            .iter()
            .filter(|d| d.kind == SharedKind::Material)
        {
            if let Err(message) = resolve::material(&with_self, path, &decl.name) {
                out.push(FeaSyntaxDiagnostic::coded(
                    "lang.module.material.extends",
                    decl.span_of("extends"),
                    message,
                ));
            }
        }
    }
    out
}

/// Warnings about a module's shared declarations: each `rule` of a type no check reads yet
/// (`rule min_wall : minimum_thickness = { … }`). A part reads only the bend rules
/// ([`runmat_cad::model::sheet_metal::tables::BEND_RULE_TYPES`]).
pub fn warnings(text: &str) -> Vec<FeaSyntaxDiagnostic> {
    use runmat_cad::model::sheet_metal::tables::{unchecked_rule_message, BEND_RULE_TYPES};
    shared::read_module(text)
        .declarations
        .iter()
        .filter(|d| d.kind == SharedKind::Rule)
        .filter_map(|d| {
            let rule_type = d.type_text.as_deref()?;
            (!BEND_RULE_TYPES.contains(&rule_type)).then(|| {
                FeaSyntaxDiagnostic::coded(
                    "lang.module.rule.unchecked",
                    d.name_span,
                    unchecked_rule_message(&d.name, rule_type),
                )
            })
        })
        .collect()
}

/// The printed form of a module: its imports, re-exports, library entries (the circuit
/// printer's) and shared declarations, without comments.
pub fn print(path: &str, text: &str) -> Result<String, Vec<FeaSyntaxDiagnostic>> {
    let module = shared::read_module(text);
    let shape: Vec<_> = module.diagnostics.clone();
    if !shape.is_empty() {
        return Err(shape);
    }
    let mut out = String::new();
    for line in print_imports(&module.imports) {
        out.push_str(&line);
        out.push('\n');
    }
    for line in print_imports(&module.reexports) {
        out.push_str(&line.replacen("import ", "export ", 1));
        out.push('\n');
    }
    if !module.library_entries.is_empty() {
        let parsed = runmat_circuit::syntax::parse_circuit(path, text);
        let design = match parsed.design {
            Some(design) if parsed.diagnostics.is_empty() => design,
            _ => return Err(parsed.diagnostics),
        };
        let printed = runmat_circuit::syntax::print_circuit(&design).map_err(|e| {
            vec![FeaSyntaxDiagnostic::coded(
                "lang.module.print",
                Default::default(),
                e.0,
            )]
        })?;
        // The circuit printer writes the module's imports too; they are printed above.
        for line in printed
            .lines()
            .skip_while(|l| l.starts_with("import ") || l.is_empty())
        {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !module.declarations.is_empty() {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(&shared::print_module_declarations(&module.declarations));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOP: &str = "import { s235 } from \"./steel.module\"\n\n// Woods.\n/// White oak\nmaterial oak = { mass_density = 700 kg/m^3, elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 }, thermal = { conductivity = 0.17 W/m/K } }\nmaterial frame = { extends = s235 }\nprivate material scrap = { mass_density = 1 kg/m^3 }\n";

    #[test]
    fn a_module_formats_with_its_comments_and_checks_its_imports() {
        let mut files = Files::new();
        files.insert(
            "/w/steel.module".into(),
            "material s235 = { mass_density = 7850 kg/m^3 }\n".into(),
        );
        files.insert("/w/shop.module".into(), SHOP.into());
        let formatted = crate::format::format_design("/w/shop.module", SHOP, &files).unwrap();
        assert!(
            formatted.contains(
                "// Woods.\n/// White oak\nmaterial oak = {\n    mass_density = 700 kg/m^3\n"
            ),
            "{formatted}"
        );
        assert!(formatted.contains("private material scrap = { mass_density = 1 kg/m^3 }"));
        assert_eq!(
            crate::format::format_design("/w/shop.module", &formatted, &files).unwrap(),
            formatted
        );
        assert!(diagnostics("/w/shop.module", SHOP, &files).is_empty());
        let wrong = SHOP.replace("{ s235 }", "{ s355 }");
        let found = diagnostics("/w/shop.module", &wrong, &files);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].message.contains("declares no `s355`"), "{found:?}");
        assert_eq!(dependencies("/w/shop.module", SHOP), ["/w/steel.module"]);
    }

    #[test]
    fn a_rule_of_a_type_no_check_reads_is_a_warning_on_its_name() {
        let text = "rule shop_k : k_factor = { k = 0.42 }\nrule min_wall : minimum_thickness = { value = 1.5 mm }\n";
        let found = warnings(text);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].stable_code(), "lang.module.rule.unchecked");
        assert_eq!(&text[found[0].span.start..found[0].span.end], "min_wall");
        assert!(found[0].message.contains("not used by any check yet"));
        assert!(diagnostics("/w/shop.module", text, &Files::new()).is_empty());
    }
}
