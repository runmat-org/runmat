//! A drawing sheet is a scope: `sheet s1 { format = a3  view front = …  table bom = … }`. Its
//! views and tables take their sheet from the block, and structured edits write them there.

use runmat_cad::modules::ModuleScope;
use runmat_cad::syntax::edit::diff_source_in;
use runmat_cad::syntax::{parse_drawing_in, DRAWING};

const PART: &str = "part plate {\n    sketch s1 on origin.xy {\n        rectangle r = { corner = [0 mm, 0 mm], width = 40 mm, height = 20 mm }\n    }\n    feature body = extrude(profile = sketch.s1, distance = 5 mm)\n}\n";

const SOURCE: &str = "import { plate } from \"./plate.part\"\n\ndrawing plate {\n    format a3 = { size = { size = iso, name = A3 }, title_block = [] }\n\n    sheet s1 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        // The main view.\n        view front = standard(orientation = front, model = plate, at = [100, 100] mm, display = visible_lines)\n\n        table bom = bom(view = front)\n    }\n\n    sheet s2 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        view top = standard(orientation = top, model = plate, at = [100, 100] mm, display = visible_lines)\n    }\n\n    annotation n1 = note(text = \"X\", view = front)\n}\n";

fn scope(source: &str) -> ModuleScope {
    ModuleScope::from_files([("/p/plate.part", PART), ("/p/plate.drawing", source)])
}

fn parse(source: &str) -> runmat_cad::syntax::Parsed<runmat_cad::drawing::DrawingDocument> {
    parse_drawing_in("/p/plate.drawing", source, &scope(source))
}

#[test]
fn views_and_tables_take_their_sheet_from_the_block() {
    let parsed = parse(SOURCE);
    assert!(parsed.diagnostics.is_empty(), "{:#?}", parsed.diagnostics);
    let document = parsed.document.expect("a drawing");
    let sheets: Vec<&str> = document.sheets.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(sheets, ["s1", "s2"]);
    assert_eq!(document.views[0].sheet, "s1");
    assert_eq!(document.views[1].sheet, "s2");
    assert_eq!(document.tables[0].sheet, "s1");
    assert_eq!(document.sheet_label("s2"), "2");
    assert!(parsed.spans.spans.contains_key("sheet.s1"));
    assert!(parsed.spans.spans.contains_key("view.front"));
}

#[test]
fn a_view_outside_a_sheet_or_naming_its_sheet_is_an_error() {
    let outside = SOURCE.replace(
        "    annotation n1",
        "    view side = standard(orientation = right, model = plate, at = [200, 100] mm)\n    annotation n1",
    );
    let parsed = parse(&outside);
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.message.contains("a `view` is written inside its sheet")),
        "{:#?}",
        parsed.diagnostics
    );
    let named = SOURCE.replace(
        "orientation = top, model",
        "orientation = top, sheet = \"s2\", model",
    );
    let parsed = parse(&named);
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.message.contains("`sheet` comes from the enclosing")),
        "{:#?}",
        parsed.diagnostics
    );
    let annotation = SOURCE.replace(
        "        table bom",
        "        annotation n2 = note(text = \"Y\", view = front)\n        table bom",
    );
    let parsed = parse(&annotation);
    assert!(
        parsed
            .diagnostics
            .iter()
            .any(|d| d.message.contains("`annotation` is written outside it")),
        "{:#?}",
        parsed.diagnostics
    );
}

#[test]
fn an_added_view_goes_inside_its_sheet_and_a_moved_one_changes_blocks() {
    let parsed = parse(SOURCE);
    let mut document = parsed.document.clone().expect("a drawing");
    let mut side = document.views[0].clone();
    side.name = "side".into();
    side.at = [250.0, 100.0];
    document.views.push(side);
    let change = diff_source_in(
        &DRAWING,
        "/p/plate.drawing",
        SOURCE,
        &document,
        &parsed.uses,
        &[],
        &scope(SOURCE),
    )
    .expect("an edit");
    assert!(!change.reprinted, "{}", change.source);
    let sheet = change.source.find("sheet s1 {").unwrap();
    let close = sheet + change.source[sheet..].find("\n    }\n").unwrap();
    let side = change.source.find("view side =").expect("the new view");
    assert!(sheet < side && side < close, "{}", change.source);
    assert!(change.source.contains("// The main view."));
    // The file reads back with the new view among its sheet's views.
    let side = document.views.remove(2);
    document.views.insert(1, side);
    assert_eq!(parse(&change.source).document, Some(document.clone()));

    // The top view moves to the first sheet.
    document.views[2].sheet = "s1".into();
    let change = diff_source_in(
        &DRAWING,
        "/p/plate.drawing",
        SOURCE,
        &document,
        &parsed.uses,
        &[],
        &scope(SOURCE),
    )
    .expect("an edit");
    let top = change.source.find("view top =").unwrap();
    let second = change.source.find("sheet s2 {").unwrap();
    assert!(top < second, "{}", change.source);
    assert_eq!(parse(&change.source).document, Some(document));
}

#[test]
fn removing_a_sheet_removes_its_views_with_it() {
    let parsed = parse(SOURCE);
    let mut document = parsed.document.clone().expect("a drawing");
    document.sheets.retain(|s| s.name != "s2");
    document.views.retain(|v| v.sheet != "s2");
    let change = diff_source_in(
        &DRAWING,
        "/p/plate.drawing",
        SOURCE,
        &document,
        &parsed.uses,
        &[],
        &scope(SOURCE),
    )
    .expect("an edit");
    assert!(!change.source.contains("sheet s2"), "{}", change.source);
    assert!(!change.source.contains("view top"), "{}", change.source);
    assert_eq!(parse(&change.source).document, Some(document));
}
