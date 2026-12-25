//! A drawing view of an imported assembly shows one of the assembly's named exploded states
//! (`exploded = <name>`): the check finds the state in the assembly, and the view's lines and
//! balloons are drawn with the moved occurrences where the state puts them.

use super::compile_json;
use crate::runtime::Files;
use serde_json::Value;

const BRACKET: &str = include_str!("../../../tests/corpus/documents/bracket.part");

/// Two brackets side by side; the `service` state lifts `b` 50 mm along +Z.
const RIG: &str = "import { bracket } from \"../parts/bracket.part\"\n\nassembly rig {\n    instance a : bracket\n    instance b : bracket = {\n        placement = offset(translation = [100 mm, 0 mm, 0 mm])\n    }\n    exploded service = { steps = [\n        { id = lift_b, occurrences = [[{ name = b }]], motion = translate(direction = { direction = vector, vector = [0, 0, 1] }, distance = 50 mm) }\n    ] }\n}\n";

fn drawing(exploded: &str) -> String {
    format!(
        "import {{ rig }} from \"../assemblies/rig.assembly\"\n\ndrawing rig {{\n    format a3 = {{ size = iso(name = A3), title_block = [] }}\n\n    sheet s1 {{\n        format = a3\n        scale = 1/5\n        projection = third_angle\n\n        view plain = standard(orientation = front, model = rig, at = [100, 150] mm, display = visible_lines)\n        view service = standard(orientation = front, model = rig, at = [300, 150] mm, display = visible_lines{exploded})\n\n        table parts = bom(view = service)\n    }}\n\n    annotation b1 = balloon(occurrence = [{{ name = b }}], table = parts, view = service)\n}}\n"
    )
}

fn compile(exploded: &str) -> Value {
    compile_text(&drawing(exploded))
}

fn compile_text(drawing: &str) -> Value {
    // The drawing and the assembly sit in sibling folders, as in a product's project.
    let files: Files = [
        ("/p/parts/bracket.part".to_owned(), BRACKET.to_owned()),
        ("/p/assemblies/rig.assembly".to_owned(), RIG.to_owned()),
    ]
    .into();
    let files = crate::test_materials::with(files);
    serde_json::from_str(&compile_json("/p/drawings/rig.drawing", drawing, &files)).unwrap()
}

/// The highest point of a view's visible lines (mm, up the view).
fn top(out: &Value, view: &str) -> f64 {
    out["projection"]["data"]["hlr"][view]["visible"]
        .as_array()
        .unwrap_or_else(|| panic!("no lines for {view}: {}", out["diagnostics"]))
        .iter()
        .flat_map(|l| {
            l.as_array()
                .unwrap()
                .chunks(2)
                .map(|p| p[1].as_f64().unwrap())
                .collect::<Vec<_>>()
        })
        .fold(f64::MIN, f64::max)
}

fn messages(out: &Value) -> Vec<String> {
    let data = &out["projection"]["data"];
    out["diagnostics"]
        .as_array()
        .into_iter()
        .chain(data["diagnostics"].as_array())
        .flatten()
        .map(|d| d["message"].as_str().unwrap_or_default().to_owned())
        .collect()
}

#[test]
fn a_view_shows_an_exploded_state_its_imported_assembly_declares() {
    let out = compile(", exploded = service");
    let messages = messages(&out);
    assert!(
        !messages.iter().any(|m| m.contains("does not declare")),
        "{messages:#?}"
    );
    // The view draws `b` lifted 50 mm; the plain view draws it assembled.
    let lift = top(&out, "service") - top(&out, "plain");
    assert!((lift - 50.0).abs() < 0.5, "lifted {lift} mm");
    // The view says which state it drew, with each moved occurrence's transform.
    let exploded = &out["projection"]["data"]["hlr"]["service"]["exploded"];
    assert_eq!(exploded["name"], "service", "{exploded}");
    assert!(exploded["occurrences"]["b"].is_array(), "{exploded}");
    assert!(out["projection"]["data"]["hlr"]["plain"]["exploded"].is_null());
}

#[test]
fn a_view_naming_a_state_its_assembly_does_not_declare_is_an_error() {
    let out = compile(", exploded = overhaul");
    let messages = messages(&out);
    assert!(
        messages.iter().any(|m| m
            == "view `service` shows exploded view `overhaul`, which `../assemblies/rig.assembly` does not declare"
            || m.contains("exploded view `overhaul`")),
        "{messages:#?}"
    );
}

/// The sheet's marks for balloon `b1`: its circle's centre, and where its leader ends.
fn balloon(out: &Value) -> ([f64; 2], [f64; 2]) {
    let layout = &out["projection"]["data"]["layouts"]["s1"];
    let circles: Vec<[f64; 3]> = layout["primitives"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["id"] == "annotation:b1" && p["shape"]["type"] == "circle")
        .map(|p| ["x", "y", "r"].map(|k| p["shape"][k].as_f64().unwrap()))
        .collect();
    let [body, dot] = circles.as_slice() else {
        panic!("{circles:?}: {}", layout["findings"]);
    };
    assert!(dot[2] < body[2]);
    ([body[0], body[1]], [dot[0], dot[1]])
}

/// The view's findings by code.
fn codes(out: &Value) -> Vec<String> {
    out["projection"]["data"]["layouts"]["s1"]["findings"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|f| f["code"].as_str().unwrap_or_default().to_owned())
        .collect()
}

#[test]
fn a_balloon_ends_on_its_part_where_the_exploded_state_puts_it() {
    let out = compile(", exploded = service");
    let (_, tip) = balloon(&out);
    // `b` is a 80 x 10 mm plate edge at 1:5, lifted clear above `a`: the view's upper right.
    let lines = out["projection"]["data"]["layouts"]["s1"]["primitives"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["id"] == "view:service" && p["style"] == "visible")
        .flat_map(|p| {
            let points = p["shape"]["points"].as_array().unwrap();
            points
                .chunks(2)
                .map(|c| [c[0].as_f64().unwrap(), c[1].as_f64().unwrap()])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let top = lines.iter().map(|p| p[1]).fold(f64::MIN, f64::max);
    let right = lines.iter().map(|p| p[0]).fold(f64::MIN, f64::max);
    let of_b: Vec<_> = lines.iter().filter(|p| p[1] > top - 4.0).collect();
    let (low, left) = of_b
        .iter()
        .fold((f64::MAX, f64::MAX), |m, p| (m.0.min(p[1]), m.1.min(p[0])));
    assert!(
        tip[0] > left && tip[0] < right && tip[1] > low && tip[1] < top,
        "{tip:?} is outside {left}..{right}, {low}..{top}"
    );
    assert!(
        !codes(&out).iter().any(|c| c.starts_with("balloon")),
        "{:?}",
        codes(&out)
    );
}

#[test]
fn a_balloon_placed_by_hand_stays_there() {
    let placed = drawing(", exploded = service").replace(
        "view = service)\n}",
        "view = service, at = [340, 230] mm)\n}",
    );
    let (center, _) = balloon(&compile_text(&placed));
    assert_eq!(center, [340.0, 230.0]);
}

#[test]
fn a_table_or_a_balloon_past_the_border_is_a_finding() {
    let text = drawing(", exploded = service");
    assert!(!codes(&compile_text(&text)).contains(&"off_sheet".to_owned()));
    for off in [
        text.replace(
            "bom(view = service)",
            "bom(view = service, at = [60, 12] mm)",
        ),
        text.replace(
            "view = service)\n}",
            "view = service, at = [340, 291] mm)\n}",
        ),
    ] {
        let out = compile_text(&off);
        assert!(
            codes(&out).contains(&"off_sheet".to_owned()),
            "{:?}",
            codes(&out)
        );
    }
}

#[test]
fn a_parts_list_at_the_sheets_corner_is_told_to_take_its_standard_place() {
    let text = drawing(", exploded = service");
    let off = |at: &str| -> Vec<String> {
        let table = format!("bom(view = service{at})");
        let out = compile_text(&text.replace("bom(view = service)", &table));
        let findings = out["projection"]["data"]["layouts"]["s1"]["findings"].as_array();
        let off = findings
            .unwrap()
            .iter()
            .filter(|f| f["code"] == "off_sheet");
        off.map(|f| f["message"].as_str().unwrap().to_owned())
            .collect()
    };
    let told = off(", at = [0, 0] mm");
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told[0].contains("delete the table's `at`"), "{told:?}");
    let told = off(", at = [60, 12] mm");
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told[0].ends_with("; move it inside"), "{told:?}");
    assert_eq!(off(""), Vec::<String>::new());
}
