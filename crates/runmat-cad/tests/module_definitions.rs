//! Feature definitions, tables and rules a part imports from a `.module` are used where the
//! part's own are: `boss(h = 8 mm)` calls an imported `feature_def` as it calls one written in
//! the part, and `sheet_metal = { gauges = shop_gauges, bend_table = shop_k }` reads an imported
//! gauge table and bend rule as it reads a built-in one. Printing writes the import line and the
//! call, never the imported definition.

mod common;
use common::*;
use runmat_cad::model::detail::LibraryInstance;
use runmat_cad::model::sheet_metal::tables::{self, Imported};
use runmat_cad::model::sheet_metal::BendRule;
use runmat_cad::model::{FeatureKind, PartDocument};
use runmat_cad::modules::ModuleScope;
use runmat_cad::syntax::{grammar_parse_in, print_part, PART};

const SHOP: &str = "\
feature_def boss {
    input h : length = 5 mm
    sketch s on origin.xy {
        q1 = line(start = [60 mm, 10 mm], end = [70 mm, 10 mm])
        q2 = line(start = [70 mm, 10 mm], end = [70 mm, 20 mm])
        q3 = line(start = [70 mm, 20 mm], end = [60 mm, 20 mm])
        q4 = line(start = [60 mm, 20 mm], end = [60 mm, 10 mm])
    }
    feature e = extrude(profile = sketch.s, distance = input.h)
}
table shop_gauges : gauge = { rows = [{ gauge = 16, thickness = 1.5 mm, bend_radius = 2 mm, k = 0.4 }] }
table shop_bends : bend = { rows = [{ thickness = 1.5 mm, radius = 2 mm, angle = 90 deg, allowance = 3.6 mm }] }
rule shop_k : k_factor = { k = 0.42 }
rule min_wall : minimum_thickness = { value = 1.5 mm }
";

const BLOCK: &str = "    sketch s1 on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])
        l2 = line(start = [80 mm, 0 mm], end = [80 mm, 50 mm])
        l3 = line(start = [80 mm, 50 mm], end = [0 mm, 50 mm])
        l4 = line(start = [0 mm, 50 mm], end = [0 mm, 0 mm])
    }
    feature body = extrude(profile = sketch.s1, distance = 10 mm)
";

fn parse(text: &str) -> runmat_cad::syntax::Parsed<PartDocument> {
    let scope = ModuleScope::from_files([("/w/shop.module", SHOP), ("/w/plate.part", text)]);
    grammar_parse_in(&PART, "/w/plate.part", text, &scope)
}

fn instance(doc: &PartDocument, id: &str) -> LibraryInstance {
    match &doc.features.iter().find(|f| f.id.0 == id).unwrap().kind {
        FeatureKind::Library(inst) => inst.clone(),
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_imported_feature_def_is_called_as_a_local_one_is() {
    let text = format!(
        "import {{ boss }} from \"./shop.module\"\n\npart plate {{\n{BLOCK}    feature boss1 = boss(h = 8 mm, mode = add)\n}}\n"
    );
    let parsed = parse(&text);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.clone().unwrap();
    let inst = instance(&doc, "boss1");
    assert_eq!(inst.def, "feature_def.boss");
    assert_eq!(inst.args.len(), 1);
    let def = doc.feature_defs.iter().find(|d| d.name == "boss").unwrap();
    assert_eq!(def.import.as_deref(), Some("/w/shop.module"));
    assert_eq!(def.params.len(), 1);
    assert_eq!(def.features.len(), 2);

    // It regenerates: the definition's sketch and extrude, under the instance's name.
    let r = Env::new().regen(&doc);
    assert_clean(&r);
    let (expanded, errors) = doc.expand_library();
    assert!(errors.is_empty(), "{errors:?}");
    assert!(expanded.features.iter().any(|f| f.id.0 == "boss1.e"));

    // Printing writes the import and the call, not the definition.
    let printed = print_part(&doc, &parsed.uses).unwrap();
    assert!(
        printed.contains("    feature boss1 = boss(h = 8 mm, mode = add)\n"),
        "{printed}"
    );
    assert!(!printed.contains("feature_def"), "{printed}");
    assert!(!printed.contains("library("), "{printed}");
    assert_eq!(printed, text);
    assert_eq!(parse(&printed).document, Some(doc.clone()));

    // A definition written in the part is called the same way, and lowers to the same instance.
    let local = format!(
        "part plate {{\n{BLOCK}    feature boss1 = boss(h = 8 mm, mode = add)\n\n    feature_def boss = {{ params = [{{ name = h, kind = length, default = 5 mm }}], features = [] }}\n}}\n"
    );
    let parsed = parse(&local);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let local_doc = parsed.document.clone().unwrap();
    assert_eq!(instance(&local_doc, "boss1"), inst);
    assert_eq!(print_part(&local_doc, &parsed.uses).unwrap(), local);
}

#[test]
fn an_imported_feature_def_with_a_local_twin_is_an_error_on_the_import() {
    let text = format!(
        "import {{ boss }} from \"./shop.module\"\n\npart plate {{\n{BLOCK}\n    feature_def boss = {{\n        params = []\n        features = []\n    }}\n}}\n"
    );
    let parsed = parse(&text);
    assert!(
        parsed.diagnostics.iter().any(|d| d
            .message
            .contains("`boss` is imported here and also declared in this file")),
        "{:#?}",
        parsed.diagnostics
    );
}

#[test]
fn imported_tables_and_rules_are_the_parts_sheet_metal_tables() {
    let text = "import { shop_gauges, shop_bends, shop_k, min_wall } from \"./shop.module\"\n\npart plate {\n    sheet_metal = { gauges = shop_gauges, gauge = \"16\", bend_table = shop_k }\n}\n";
    let parsed = parse(text);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.clone().unwrap();
    let imports = &doc.sheet_metal_imports;
    // A design rule of another type is not a bend rule: no check reads it yet.
    assert!(matches!(
        imports.get("min_wall"),
        Some(Imported::Unchecked { rule_type }) if rule_type == "minimum_thickness"
    ));
    let read = |_: &str| None;
    let gauges = tables::gauge_table("shop_gauges", imports, &read).unwrap();
    assert_eq!(gauges.rows.len(), 1);
    assert_eq!(gauges.rows[0].gauge, "16");
    assert!((gauges.rows[0].thickness - 0.0015).abs() < 1e-12);
    assert!((gauges.rows[0].bend_radius - 0.002).abs() < 1e-12);
    assert!((gauges.rows[0].k_factor - 0.4).abs() < 1e-12);
    match tables::bend_rule("shop_bends", imports, &read).unwrap() {
        BendRule::Table { table } => {
            assert!((table.rows[0].angle - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
            assert!((table.rows[0].allowance - 0.0036).abs() < 1e-12);
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        tables::bend_rule("shop_k", imports, &read).unwrap(),
        BendRule::KFactor { .. }
    ));
    assert!(tables::gauge_table("shop_k", imports, &read)
        .unwrap_err()
        .contains("`gauges` names a `table shop_k : gauge`"));
    assert!(matches!(
        imports.get("shop_gauges"),
        Some(Imported::Gauges { .. })
    ));
    // A bare name is not a project file.
    assert!(tables::files(doc.sheet_metal.as_ref().unwrap()).is_empty());

    // The part's tables resolve with no file read, and printing keeps the names.
    let (_, problems) = tables::resolve(&doc, &read);
    assert!(problems.is_empty(), "{problems:?}");
    assert_eq!(print_part(&doc, &parsed.uses).unwrap(), text);
}

#[test]
fn a_table_of_an_unknown_type_is_an_error_on_the_import() {
    let shop = "table odd : sizes = { rows = [] }\n";
    let text = "import { odd } from \"./shop.module\"\n\npart plate {\n}\n";
    let scope = ModuleScope::from_files([("/w/shop.module", shop), ("/w/plate.part", text)]);
    let parsed = grammar_parse_in::<PartDocument>(&PART, "/w/plate.part", text, &scope);
    assert!(
        parsed.diagnostics.iter().any(|d| d
            .message
            .contains("a table's type is `gauge` or `bend`, not `sizes`")),
        "{:#?}",
        parsed.diagnostics
    );
}

/// `import * as shop` brings in every name the module exports as `shop.<name>`, through the same
/// resolution as named imports: a feature definition is called as `shop.boss(…)`, and tables,
/// rules, constants and materials are named `shop.<name>` where a named import's local name goes.
#[test]
fn a_namespace_import_names_definitions_tables_rules_constants_and_materials() {
    let shop = format!(
        "{SHOP}input wall_t : length = 3 mm\nmaterial oak = {{ mass_density = 700 kg/m^3 }}\n"
    );
    let text = format!(
        "import * as shop from \"./shop.module\"\n\npart plate {{\n    let rim = shop.wall_t * 2\n\n{BLOCK}    feature boss1 = shop.boss(h = 8 mm, mode = add)\n\n    output plate = {{ body = feature.body.body, material = shop.oak }}\n\n    sheet_metal = {{ gauges = shop.shop_gauges, gauge = \"16\", bend_table = shop.shop_k }}\n}}\n"
    );
    let scope =
        ModuleScope::from_files([("/w/shop.module", shop.as_str()), ("/w/plate.part", &text)]);
    let parsed = grammar_parse_in::<PartDocument>(&PART, "/w/plate.part", &text, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.clone().unwrap();

    // The call lowers to the instance a named import gives, under the namespaced name.
    let inst = instance(&doc, "boss1");
    assert_eq!(inst.def, "feature_def.shop.boss");
    let def = doc
        .feature_defs
        .iter()
        .find(|d| d.name == "shop.boss")
        .unwrap();
    assert_eq!(def.import.as_deref(), Some("/w/shop.module"));
    let r = Env::new().regen(&doc);
    assert_clean(&r);
    let (expanded, errors) = doc.expand_library();
    assert!(errors.is_empty(), "{errors:?}");
    assert!(expanded.features.iter().any(|f| f.id.0 == "boss1.e"));

    // Tables and rules: the same lookup, by the namespaced name; neither is a project file.
    let imports = &doc.sheet_metal_imports;
    let read = |_: &str| None;
    assert_eq!(
        tables::gauge_table("shop.shop_gauges", imports, &read)
            .unwrap()
            .rows
            .len(),
        1
    );
    assert!(matches!(
        tables::bend_rule("shop.shop_k", imports, &read).unwrap(),
        BendRule::KFactor { .. }
    ));
    assert!(tables::files(doc.sheet_metal.as_ref().unwrap()).is_empty());
    let (_, problems) = tables::resolve(&doc, &read);
    assert!(problems.is_empty(), "{problems:?}");

    // The constant and the material.
    let wall = doc.lets.iter().find(|l| l.name.0 == "shop.wall_t").unwrap();
    assert!(wall.import.is_some());
    assert!(parsed.materials.contains_key("shop.oak"));

    // Printing writes the namespace import and the namespaced names back as written.
    let printed = print_part(&doc, &parsed.uses).unwrap();
    assert_eq!(printed, text);
}

/// An imported table or rule named like a built-in one takes its place, and the part says so on
/// the import line; an imported rule of a type no check reads is a warning there.
#[test]
fn imports_that_hide_a_built_in_or_that_no_check_reads_are_noted_on_the_import() {
    use runmat_cad::diagnostics::{DiagCode, Severity};
    let shop = "table steel : gauge = { rows = [{ gauge = 16, thickness = 1.5 mm, bend_radius = 2 mm, k = 0.4 }] }\nrule din6935 : k_factor = { k = 0.5 }\nrule min_wall : minimum_thickness = { value = 1.5 mm }\n";
    let text = format!(
        "import {{ steel, din6935, min_wall }} from \"./shop.module\"\n\npart plate {{\n{BLOCK}}}\n"
    );
    let scope = ModuleScope::from_files([("/w/shop.module", shop), ("/w/plate.part", &text)]);
    let parsed = grammar_parse_in::<PartDocument>(&PART, "/w/plate.part", &text, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.clone().unwrap();
    let mut r = Env::new().regen(&doc);
    assert_clean(&r);
    r.diagnostics.attach_spans(&parsed.spans);
    let import_line = text.find("import").unwrap() as u32;
    let notes: Vec<_> = r
        .diagnostics
        .diagnostics
        .iter()
        .filter(|d| {
            matches!(
                d.code,
                DiagCode::ImportShadowsBuiltin | DiagCode::ImportUncheckedRule
            )
        })
        .collect();
    assert_eq!(notes.len(), 3, "{notes:#?}");
    for d in &notes {
        assert_eq!(
            d.span.as_ref().map(|s| s.start),
            Some(import_line),
            "{d:#?}"
        );
    }
    let shadow = |name: &str| {
        notes
            .iter()
            .find(|d| d.message.contains("built-in") && d.message.contains(&format!("`{name}`")))
            .unwrap_or_else(|| panic!("{notes:#?}"))
    };
    assert_eq!(shadow("steel").severity, Severity::Info);
    assert!(shadow("steel")
        .message
        .contains("built-in gauge table `steel`"));
    assert!(shadow("din6935")
        .message
        .contains("built-in bend rule `din6935`"));
    let unchecked = notes
        .iter()
        .find(|d| d.code == DiagCode::ImportUncheckedRule)
        .unwrap();
    assert_eq!(unchecked.severity, Severity::Warning);
    assert!(
        unchecked.message.contains(
            "rule `min_wall` is a `minimum_thickness` rule, which is not used by any check yet"
        ),
        "{}",
        unchecked.message
    );
    // Naming it as the bend table says why it isn't one.
    assert!(
        tables::bend_rule("min_wall", &doc.sheet_metal_imports, &|_| None)
            .unwrap_err()
            .contains("not used by any check yet")
    );
}
