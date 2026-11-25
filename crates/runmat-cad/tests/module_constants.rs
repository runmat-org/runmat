//! Inputs a part imports from a `.module` are constants of the part: it reads them as `wall_t`
//! or `let.wall_t`, also alone in a value position (`distance = wall_t`), their values are
//! checked against their declared kinds, and printing the part writes only the import line and
//! each use as the bare name.

use runmat_cad::model::PartDocument;
use runmat_cad::modules::ModuleScope;
use runmat_cad::syntax::{grammar_parse_in, print_part, PART};
use runmat_cad::units::Units;
use runmat_cad::value::{Evaluator, NoDynamicValues};
use std::collections::BTreeMap;

const SHOP: &str = "input wall_t : length = 3 mm\ninput count : count = 4\nprivate input secret : length = 1 mm\ninput loose : length\n";

fn part(body: &str) -> String {
    format!("import {{ wall_t, count }} from \"./shop.module\"\n\npart plate {{\n{body}}}\n")
}

fn parse(shop: &str, text: &str) -> runmat_cad::syntax::Parsed<PartDocument> {
    let scope = ModuleScope::from_files([("/w/shop.module", shop), ("/w/plate.part", text)]);
    grammar_parse_in(&PART, "/w/plate.part", text, &scope)
}

#[test]
fn an_imported_input_is_a_checked_constant_of_the_part() {
    let text = part("    input width : length = 40 mm\n    let rim = wall_t * 2\n    let edge : length = let.wall_t + input.width\n    let spare : length = let.wall_t\n");
    let parsed = parse(SHOP, &text);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.unwrap();
    let wall = doc.lets.iter().find(|l| l.name.0 == "wall_t").unwrap();
    assert_eq!(
        wall.import.as_ref().map(|f| f.0.as_str()),
        Some("/w/shop.module")
    );
    let ev = Evaluator {
        units: &Units,
        dynamic: &NoDynamicValues,
    };
    let env = ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    assert!(env.failed.is_empty(), "{:?}", env.failed);
    let si = |name: &str| env.lets.iter().find(|(n, _)| n.0 == name).unwrap().1.si;
    assert!((si("wall_t") - 0.003).abs() < 1e-12);
    assert!((si("rim") - 0.006).abs() < 1e-12);
    assert!((si("edge") - 0.043).abs() < 1e-12);
    assert!((si("spare") - 0.003).abs() < 1e-12);
    assert!((si("count") - 4.0).abs() < 1e-12);

    // Printing writes the import, not the constants.
    let printed = print_part(&doc, &parsed.uses).unwrap();
    assert!(!printed.contains("let wall_t"), "{printed}");
    assert!(
        printed.contains("import { wall_t, count } from \"./shop.module\""),
        "{printed}"
    );
    let again = parse(SHOP, &printed);
    assert!(
        again.diagnostics.is_empty(),
        "{:#?}\n{printed}",
        again.diagnostics
    );
    assert_eq!(again.document.unwrap().lets, doc.lets);
}

#[test]
fn an_imported_input_of_the_wrong_kind_fails_where_it_is_declared() {
    let shop = "input wall_t : length = 3 kg\ninput count : count = 4\n";
    let parsed = parse(shop, &part("    let rim = wall_t * 2\n"));
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.unwrap();
    let ev = Evaluator {
        units: &Units,
        dynamic: &NoDynamicValues,
    };
    let env = ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    assert!(env.failed.contains_key("let.wall_t"), "{:?}", env.failed);
}

#[test]
fn imported_inputs_need_a_value_a_public_name_and_no_local_twin() {
    let shop = "input wall_t : length\ninput count : count = 4\n";
    let parsed = parse(shop, &part(""));
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.message.contains("needs a number or a quantity")),
        "{:#?}",
        parsed.diagnostics
    );
    let parsed = parse(SHOP, &part("    input wall_t : length = 2 mm\n"));
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.message.contains("also declared in this file")),
        "{:#?}",
        parsed.diagnostics
    );
    let text = "import { secret } from \"./shop.module\"\n\npart plate {\n}\n";
    let parsed = parse(SHOP, text);
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.code.as_deref() == Some("cad.import.invalid")),
        "{:#?}",
        parsed.diagnostics
    );
}

#[test]
fn an_imported_profile_is_the_member_groups_profile_and_prints_by_name() {
    let stand = include_str!("../wasm/tests/drone/mechanical/ground/launch_stand.part");
    let inline = "profile = rect_tube(width = 20 mm, height = 20 mm, wall = 1.5 mm)";
    assert!(stand.contains(inline));
    let named = format!(
        "import {{ rect_20 }} from \"./profiles.module\"\n\n{}",
        stand.replace(inline, "profile = rect_20")
    );
    let profiles =
        "profile rect_20 : rect_tube = { width = 20 mm, height = 20 mm, wall = 1.5 mm }\n";
    let scope = ModuleScope::from_files([
        ("/w/profiles.module", profiles),
        ("/w/launch_stand.part", named.as_str()),
    ]);
    let parsed = grammar_parse_in(&PART, "/w/launch_stand.part", &named, &scope);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.clone().unwrap();
    let reference = runmat_cad::syntax::parse_part("/w/launch_stand.part", stand)
        .document
        .unwrap();
    let ours = serde_json::to_string(&doc).unwrap();
    assert_eq!(
        ours.matches(",\"profile_import\":\"rect_20\"").count(),
        4,
        "{ours}"
    );
    assert_eq!(
        ours.replace(",\"profile_import\":\"rect_20\"", ""),
        serde_json::to_string(&reference).unwrap()
    );

    let printed = print_part(&doc, &parsed.uses).unwrap();
    assert_eq!(printed.matches("profile = rect_20").count(), 4, "{printed}");
    assert!(!printed.contains("rect_tube("), "{printed}");
    let again: runmat_cad::syntax::Parsed<PartDocument> =
        grammar_parse_in(&PART, "/w/launch_stand.part", &printed, &scope);
    assert!(again.diagnostics.is_empty(), "{:#?}", again.diagnostics);
    assert_eq!(again.document.unwrap(), doc);
}

#[test]
fn a_bare_imported_constant_is_a_value() {
    let text = part("    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = wall_t)\n    let depth : length = wall_t\n");
    let parsed = parse(SHOP, &text);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let doc = parsed.document.unwrap();
    // The extrusion's distance is the constant, as `let.wall_t` would be.
    let written = parse(
        SHOP,
        &text.replace("distance = wall_t", "distance = let.wall_t"),
    )
    .document
    .unwrap();
    assert_eq!(doc.features, written.features);
    let ev = Evaluator {
        units: &Units,
        dynamic: &NoDynamicValues,
    };
    let env = ev.evaluate_env(&doc.inputs, &doc.lets, &BTreeMap::new());
    assert!(env.failed.is_empty(), "{:?}", env.failed);
    let depth = env.lets.iter().find(|(n, _)| n.0 == "depth").unwrap().1.si;
    assert!((depth - 0.003).abs() < 1e-12);
    // It prints as the bare name, and reads back the same.
    let printed = print_part(&doc, &parsed.uses).unwrap();
    assert!(printed.contains("distance = wall_t"), "{printed}");
    assert!(printed.contains("let depth : length = wall_t"), "{printed}");
    let again = parse(SHOP, &printed);
    assert!(again.diagnostics.is_empty(), "{:#?}", again.diagnostics);
    assert_eq!(again.document.unwrap().features, doc.features);
    // A word that names no let is still the error that says what to write.
    let wrong = parse(SHOP, &text.replace("distance = wall_t", "distance = wall"));
    assert!(
        wrong
            .diagnostics
            .iter()
            .any(|d| d.message.contains("write `input.wall` for an input")),
        "{:#?}",
        wrong.diagnostics
    );
}
