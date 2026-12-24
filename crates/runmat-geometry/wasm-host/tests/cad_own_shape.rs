//! An assembly's display says which of its shapes are a part file's own, so a reader can show the
//! part by itself from the assembly's answer. A mark is only on a shape that equals the part's.

use serde_json::{json, Map, Value};

const BLOCK: &str = "part block {\n    input grow : length = 20 mm\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 20 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = input.grow)\n    configuration tall = { inputs = { grow = 40 mm } }\n}\n";

fn call(function: &str, path: &str, files: &Map<String, Value>) -> Value {
    let project = Value::Object(files.clone()).to_string();
    let request = json!({ "fn": function, "args": [path, files[path], project, "{}"] });
    runmat_geometry_wasm_host::cad::install_occt();
    serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&request.to_string())).expect("json")
}

/// The size and the faces of a display. Its triangles don't count: an assembly draws a part
/// with fewer of them than the part's own view does.
fn shape(display: &Value) -> (Vec<f64>, Vec<Value>) {
    let bodies = display["bodies"].as_array().unwrap().iter();
    let faces = bodies.flat_map(|b| b["faces"].as_array().unwrap());
    let named = faces.map(|f| f["reference"].clone()).collect();
    let mut bounds = Vec::new();
    numbers(&display["bounds"], &mut bounds);
    assert_eq!(bounds.len(), 6, "{}", display["bounds"]);
    (bounds, named)
}

fn numbers(value: &Value, out: &mut Vec<f64>) {
    match value {
        Value::Array(items) => items.iter().for_each(|v| numbers(v, out)),
        Value::Object(fields) => fields.values().for_each(|v| numbers(v, out)),
        other => out.extend(other.as_f64()),
    }
}

/// The same faces and the same size, within the 2% that coarser triangles take off a round
/// block. The other shapes below differ by a quarter of the size or by a face.
fn same_shape(a: &(Vec<f64>, Vec<Value>), b: &(Vec<f64>, Vec<Value>)) -> bool {
    let size = b.0.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    a.1 == b.1
        && a.0
            .iter()
            .zip(&b.0)
            .all(|(x, y)| (x - y).abs() < 0.02 * size)
}

/// The prototypes of a rig with `body` over the block, in placing order; the ones marked as the
/// block's own are those with the block's shape.
fn marks(body: &str) -> Vec<bool> {
    let rig = format!("import {{ block }} from \"./block.part\"\n\nassembly rig {{\n{body}}}\n");
    let files = [
        ("/p/block.part", BLOCK.to_owned()),
        ("/p/rig.assembly", rig),
    ]
    .into_iter()
    .map(|(path, text)| (path.to_owned(), Value::String(text)))
    .collect();
    let out = call("compile", "/p/rig.assembly", &files);
    let errors = out["diagnostics"].as_array().unwrap();
    assert!(
        errors.iter().all(|d| d["severity"] != "error"),
        "{errors:?}"
    );
    let alone = shape(&call("compile", "/p/block.part", &files)["display"]["data"]);
    assert_eq!(alone.1.len(), 3);
    let prototypes = out["display"]["data"]["prototypes"].as_array().unwrap();
    prototypes
        .iter()
        .map(|p| {
            assert!(p["file"].as_str().unwrap().ends_with("block.part"));
            let same = same_shape(&shape(&p["part"]), &alone);
            match p.get("own") {
                Some(own) => assert_eq!((own, same), (&json!(true), true), "{body}"),
                None => assert!(!same, "{body}: the block's own shape has no mark"),
            }
            same
        })
        .collect()
}

#[test]
fn a_shape_is_marked_as_the_parts_own_only_where_it_is() {
    // Placed twice as it is: one shape, the block's.
    let two = "    instance one : block\n    instance two : block\n";
    assert_eq!(marks(two), [true]);
    // One place cut by the assembly: its shape is the assembly's, the other's is the block's.
    let cut = "    sketch hole on origin.xy {\n        c = circle(center = [10 mm, 10 mm], radius = 3 mm)\n    }\n    operation slot = cut(profile = sketch.hole, extent = through_all, both = true, components = [one])\n";
    assert_eq!(marks(&format!("{two}{cut}")), [false, true]);
    // A named configuration, and inputs of the place's own.
    for of in [
        "{ configuration = { select = named, name = tall } }",
        "{ inputs = { grow = 30 mm } }",
    ] {
        let sized = format!("    instance one : block\n    instance two : block = {of}\n");
        assert_eq!(marks(&sized), [true, false], "{of}");
    }
}
