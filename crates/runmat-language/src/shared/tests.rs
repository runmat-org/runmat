use super::resolve::{exported, imported_materials, material};
use super::*;
use std::collections::BTreeMap;

const SHOP: &str = r##"import { s235 } from "./steel.module"

/// White oak, air dry
material oak = {
    mass_density = 700 kg/m^3
    elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 }
    color = "#a0703c"
    source = "Wood Handbook, FPL-GTR-282, Table 5-3a"
}
material oak_dry = { extends = oak, mass_density = 650 kg/m^3, elastic = { poisson_ratio = 0.3 } }
material frame = { extends = s235 }
private material scrap = { mass_density = 1 kg/m^3 }
input wall_t : length = 3 mm
profile rect_20 : rect_tube = { width = 20 mm, height = 20 mm, wall = 1.5 mm }
table steel_gauges : gauge = { rows = [{ gauge = 16, thickness = 1.519 mm, bend_radius = 1.5 mm, k = 0.44 }] }
rule min_wall : minimum_thickness = { value = 1.5 mm }
feature_def boss {
    input h : length = 5 mm
}
export { s235 as structural } from "./steel.module"
"##;

const STEEL: &str = "material s235 = { mass_density = 7850 kg/m^3 }\n";

fn files() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("/w/lib/shop.module".to_string(), SHOP.to_string()),
        ("/w/lib/steel.module".to_string(), STEEL.to_string()),
    ])
}

#[test]
fn a_module_reads_every_shared_kind() {
    let module = read_module(SHOP);
    assert!(module.diagnostics.is_empty(), "{:?}", module.diagnostics);
    let kinds: Vec<_> = module
        .declarations
        .iter()
        .map(|d| (d.kind, d.name.as_str()))
        .collect();
    assert_eq!(
        kinds,
        [
            (SharedKind::Material, "oak"),
            (SharedKind::Material, "oak_dry"),
            (SharedKind::Material, "frame"),
            (SharedKind::Material, "scrap"),
            (SharedKind::Input, "wall_t"),
            (SharedKind::Profile, "rect_20"),
            (SharedKind::Table, "steel_gauges"),
            (SharedKind::Rule, "min_wall"),
            (SharedKind::FeatureDef, "boss"),
        ]
    );
    let oak = module.declaration("oak").unwrap();
    assert_eq!(oak.doc.as_deref(), Some("White oak, air dry"));
    assert!(module.declaration("scrap").unwrap().private);
    assert_eq!(
        module.declaration("rect_20").unwrap().type_text.as_deref(),
        Some("rect_tube")
    );
    assert!(module.exports("structural") && module.exports("oak") && !module.exports("scrap"));
}

#[test]
fn shared_declarations_print_back_to_the_same_declarations() {
    let module = read_module(SHOP);
    let printed = print_module_declarations(&module.declarations);
    assert!(printed.contains("material oak = {\n    mass_density = 700 kg/m^3\n    elastic = { youngs_modulus = 11 GPa, poisson_ratio = 0.35 }\n"), "{printed}");
    assert!(
        printed.contains("private material scrap = { mass_density = 1 kg/m^3 }"),
        "{printed}"
    );
    assert!(
        printed.contains("feature_def boss {\n    input h : length = 5 mm\n}"),
        "{printed}"
    );
    let again = read_module(&printed);
    assert!(
        again.diagnostics.is_empty(),
        "{:?}\n{printed}",
        again.diagnostics
    );
    let strip = |d: &[SharedDecl]| -> Vec<(SharedKind, String, Option<SharedValue>, bool)> {
        d.iter()
            .map(|d| (d.kind, d.name.clone(), d.value.clone(), d.private))
            .collect()
    };
    assert_eq!(strip(&again.declarations), strip(&module.declarations));
    assert_eq!(print_module_declarations(&again.declarations), printed);
}

#[test]
fn a_material_is_checked_against_the_property_registry() {
    let bad = r##"material m = {
    density = 700 kg/m^3
    mass_density = 7 GPa
    elastic = { youngs_modulus = 11 GPa, poisson = 0.3 }
    fluid = { law = runny }
    color = "brown"
}
"##;
    let module = read_module(bad);
    let messages: Vec<_> = module
        .diagnostics
        .iter()
        .map(|d| (d.stable_code(), d.message.as_str()))
        .collect();
    assert_eq!(messages.len(), 5, "{messages:#?}");
    assert!(
        messages[0].1.contains("has no field `density`"),
        "{messages:#?}"
    );
    assert!(
        messages[1]
            .1
            .starts_with("mass density needs a unit of mass per volume such as kg/m^3; GPa measures force per area"),
        "{messages:#?}"
    );
    assert!(
        messages[2]
            .1
            .contains("`elastic` has no property `poisson`"),
        "{messages:#?}"
    );
    assert!(
        messages[3].1.contains("`fluid.law` is one of"),
        "{messages:#?}"
    );
    assert!(messages[4].1.contains("sRGB"), "{messages:#?}");
    assert!(messages
        .iter()
        .all(|(c, _)| c.starts_with("lang.module.material.")));
}

#[test]
fn extends_copies_then_overrides_one_property_and_reaches_imports() {
    let files = files();
    let dry = material(&files, "/w/lib/shop.module", "oak_dry").unwrap();
    assert_eq!(dry.chain, ["oak_dry", "oak"]);
    assert_eq!(dry.quantity(None, "mass_density").unwrap(), 650.0);
    assert_eq!(
        dry.quantity(Some("elastic"), "youngs_modulus").unwrap(),
        11e9
    );
    assert_eq!(dry.quantity(Some("elastic"), "poisson_ratio").unwrap(), 0.3);
    assert_eq!(dry.color(), Some("#a0703c"));
    let frame = material(&files, "/w/lib/shop.module", "frame").unwrap();
    assert_eq!(frame.quantity(None, "mass_density").unwrap(), 7850.0);
    let missing = frame.quantity(Some("thermal"), "conductivity").unwrap_err();
    assert_eq!(
        missing,
        "material `frame` (/w/lib/shop.module) has no `thermal.conductivity`"
    );
}

#[test]
fn a_cycle_of_extends_is_refused() {
    let files = BTreeMap::from([(
        "/w/a.module".to_string(),
        "material a = { extends = b }\nmaterial b = { extends = a }\n".to_string(),
    )]);
    let error = material(&files, "/w/a.module", "a").unwrap_err();
    assert!(error.contains("cycle"), "{error}");
}

#[test]
fn imports_name_public_declarations_and_re_exports() {
    let files = files();
    let found = exported(&files, "/w/lib/shop.module", "structural").unwrap();
    assert_eq!(
        (found.file.as_str(), found.name.as_str()),
        ("/w/lib/steel.module", "s235")
    );
    let private = exported(&files, "/w/lib/shop.module", "scrap").unwrap_err();
    assert!(private.contains("private"), "{private}");
    let part = r#"import { oak as wood, scrap, nothing } from "./lib/shop.module""#;
    let syntax = crate::parse_source(Dialect::Part, format!("{part}\npart p {{\n}}\n"));
    let items: Vec<_> = syntax
        .file()
        .items()
        .into_iter()
        .filter_map(|i| match i {
            Item::Import(import) => Some(import_items(&import)),
            _ => None,
        })
        .flatten()
        .collect();
    let (materials, errors) = imported_materials(&files, "/w/p.part", &items);
    assert_eq!(materials.keys().collect::<Vec<_>>(), ["wood"]);
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(errors[1].1.contains("declares no `nothing`"), "{errors:?}");
}

#[test]
fn a_misspelled_import_suggests_the_nearest_export() {
    let files = files();
    // `oka` is one letter off `oak`: the name leads the message, so the editor's quick fix
    // replaces it on the import line.
    let near = exported(&files, "/w/lib/shop.module", "oka").unwrap_err();
    assert_eq!(
        near,
        "`oka` is not declared in `/w/lib/shop.module`; did you mean `oak`?"
    );
    // A private declaration is not suggested, and a name far from every export gets none.
    let far = exported(&files, "/w/lib/shop.module", "scrapx").unwrap_err();
    assert!(!far.contains("scrap`"), "{far}");
    let none = exported(&files, "/w/lib/shop.module", "titanium").unwrap_err();
    assert_eq!(none, "`/w/lib/shop.module` declares no `titanium`");
}

#[test]
fn a_study_reads_the_materials_a_part_imports() {
    let mut files = files();
    files.insert(
        "/w/table.part".into(),
        "import { oak } from \"./lib/shop.module\"\n\npart table {\n}\n".into(),
    );
    let items = vec![UseItem {
        symbol: Some((String::new(), "oak".into())),
        from: "./table.part".into(),
        alias: None,
        revision: None,
        span: Default::default(),
    }];
    let (materials, errors) = imported_materials(&files, "/w/study.fea", &items);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(
        materials["oak"].quantity(None, "mass_density").unwrap(),
        700.0
    );
}

#[test]
fn private_feature_defs_and_parenthesized_units_read_in_a_module() {
    let source = r#"material copper = {
    mass_density = 8960 kg/m^3
    thermal = { conductivity = 390 W/(m*K), specific_heat = 385 J/(kg*K) }
}
private feature_def rib {
    input h : length = 5 mm
}
feature_def boss {
    input d : length = 8 mm
}
"#;
    let module = read_module(source);
    assert!(module.diagnostics.is_empty(), "{:?}", module.diagnostics);
    let rib = module.declaration("rib").unwrap();
    assert_eq!(rib.kind, SharedKind::FeatureDef);
    assert!(rib.private);
    assert!(!module.declaration("boss").unwrap().private);
    assert!(module.exports("boss") && !module.exports("rib"));
    let files = BTreeMap::from([("/w/m.module".to_string(), source.to_string())]);
    let copper = material(&files, "/w/m.module", "copper").unwrap();
    assert_eq!(
        copper.quantity(Some("thermal"), "conductivity").unwrap(),
        390.0
    );
    assert_eq!(
        copper.quantity(Some("thermal"), "specific_heat").unwrap(),
        385.0
    );
    let printed = print_module_declarations(&module.declarations);
    assert!(printed.contains("conductivity = 390 W/(m*K)"), "{printed}");
    assert!(printed.contains("private feature_def rib {"), "{printed}");
    let again = read_module(&printed);
    assert!(again.diagnostics.is_empty(), "{:?}", again.diagnostics);
    assert!(again.declaration("rib").unwrap().private);
}
