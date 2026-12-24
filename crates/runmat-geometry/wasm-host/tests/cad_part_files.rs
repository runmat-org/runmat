//! A sheet metal part whose gauge or bend table is a file of the project, on OCCT: everything
//! that reads the part has the table. The sheet says 2 mm and its gauge table 3 mm, so each output
//! is asked for its volume or its length; the STEP and DXF files are read back and measured. A part whose
//! library feature is a file of the project is the same part everywhere too.
//!
//! Each output is asked on a thread of its own, which has built nothing.

use base64::Engine;
use runmat_design_tools::formats::sheet::Shape;
use runmat_geometry_core::{
    ExactMassPropertiesEvaluator, GeometryEvaluationControl, GeometryEvaluationError,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

type Files = BTreeMap<String, String>;

const PART: &str = "/p/sheet.part";
const RIG: &str = "/p/rig.assembly";
const DRAWING: &str = "/p/sheet_views.drawing";

const GAUGES: &str = "gauge,thickness_mm,bend_radius_mm,k_factor\nA,3,4,0.4\n";
const BENDS: &str = "thickness_mm,radius_mm,angle_deg,allowance_mm\n2,2,90,9\n";

/// An L of 30 and 50 mm legs on its outer side, 40 mm deep, with its flat pattern. `settings` is
/// the part's table line.
fn sheet(settings: &str) -> String {
    format!(
        "part sheet {{\n{settings}    sketch s1 on origin.zx {{\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }}\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = {{ thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) }},\n    )\n    feature flat = sheet_metal.flat_pattern(fixed_face = feature.base.face.sheet(base, ordinal = 0))\n    output body = {{ body = feature.base.body }}\n}}\n"
    )
}

const VIEWS: &str = "import { sheet } from \"./sheet.part\"\n\ndrawing sheet_views {\n    format a3 = {\n        size = iso(name = A3)\n        title_block = []\n    }\n\n    sheet s1 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        view front = standard(orientation = front, model = sheet, at = [90, 90] mm, display = visible_lines)\n        view flat = flat_pattern(feature = flat, model = sheet, at = [250, 90] mm, display = visible_lines)\n    }\n}\n";

fn call(function: &str, args: &[&str]) -> Value {
    let request = json!({ "fn": function, "args": args }).to_string();
    serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&request)).expect("json")
}

/// `ask` on a thread that has built nothing.
fn fresh<T: Send>(ask: impl FnOnce() -> T + Send) -> T {
    std::thread::scope(|s| {
        s.spawn(|| {
            runmat_geometry_wasm_host::cad::install_occt();
            ask()
        })
        .join()
        .unwrap()
    })
}

/// The project of a part with `text`, its tables, an assembly that places it and its drawing.
fn project(text: String) -> Files {
    [
        (PART, text),
        ("/p/tables/g.csv", GAUGES.to_owned()),
        ("/p/tables/b.csv", BENDS.to_owned()),
        (
            RIG,
            "import { sheet } from \"./sheet.part\"\n\nassembly rig {\n    instance one : sheet\n}\n"
                .to_owned(),
        ),
        (DRAWING, VIEWS.to_owned()),
    ]
    .into_iter()
    .map(|(path, text)| (path.to_owned(), text))
    .collect()
}

fn gauged() -> Files {
    project(sheet(
        "    sheet_metal = { gauges = \"tables/g.csv\", gauge = \"A\" }\n",
    ))
}

/// The same table in a module the part imports.
fn gauged_by_a_module() -> Files {
    let part = sheet("    sheet_metal = { gauges = shop, gauge = \"16\" }\n");
    let mut files = project(format!(
        "import {{ shop }} from \"./shop.module\"\n\n{part}"
    ));
    let shop = "table shop : gauge = { rows = [{ gauge = 16, thickness = 3 mm, bend_radius = 4 mm, k = 0.4 }] }\n";
    files.insert("/p/shop.module".to_owned(), shop.to_owned());
    files
}

/// The volume in mm³ of the sheet at thickness `t` and inner bend radius `r` (mm).
fn volume(t: f64, r: f64) -> f64 {
    let bend = std::f64::consts::FRAC_PI_4 * ((r + t).powi(2) - r.powi(2));
    40.0 * (t * ((30.0 - t - r) + (50.0 - t - r)) + bend)
}

fn command(function: &str, path: &str, files: &Files, id: &str, values: Value) -> Value {
    let request = json!({ "command": id, "values": values }).to_string();
    let out = call(
        function,
        &[path, &files[path], &json!(files).to_string(), &request],
    );
    assert_eq!(out["ok"], true, "{id} on {path}: {out}");
    out
}

fn bytes(out: &Value) -> Vec<u8> {
    match (out["base64"].as_str(), out["text"].as_str()) {
        (Some(data), _) => base64::engine::general_purpose::STANDARD
            .decode(data)
            .expect("base64"),
        (None, Some(text)) => text.as_bytes().to_vec(),
        _ => panic!("no file: {out}"),
    }
}

/// The file the design tools' export wrote.
fn written_by_the_tool(out: &Value) -> Vec<u8> {
    let file = &out["data"]["files"][0];
    let content = file["content"]
        .as_str()
        .unwrap_or_else(|| panic!("no file: {out}"));
    if file["encoding"] == "base64" {
        bytes(&json!({ "base64": content }))
    } else {
        content.as_bytes().to_vec()
    }
}

struct Unlimited;
impl GeometryEvaluationControl for Unlimited {
    fn checkpoint(&self) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_iterations(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_search_work(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_allocation_bytes(&self, _count: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
}

/// The volume in mm³ of the solids in a STEP file, read back through OCCT.
fn step_volume(step: &[u8]) -> f64 {
    let imported = runmat_geometry_io::import_exact_cad(
        "sheet.step",
        step,
        runmat_geometry_io::GeometryFormat::Step,
        &runmat_geometry_io::ExactCadImportOptions::default(),
        &runmat_geometry_io::GeometryImportContext::new(),
    )
    .expect("the STEP opens");
    let evaluator = runmat_geometry_io::OcctExactEvaluator::new(&imported).unwrap();
    imported
        .topology
        .bodies
        .iter()
        .map(|body| {
            evaluator
                .mass_properties(&body.mass_properties_evaluator_id, &Unlimited)
                .expect("it has a volume")
                .volume_m3
                .canonical_value()
                * 1e9
        })
        .sum()
}

/// The volume in mm³ inside a binary STL's triangles.
fn stl_volume(stl: &[u8]) -> f64 {
    let count = u32::from_le_bytes(stl[80..84].try_into().unwrap()) as usize;
    let number = |at: usize| f32::from_le_bytes(stl[at..at + 4].try_into().unwrap()) as f64;
    (0..count)
        .map(|t| {
            let p = |v: usize| [0, 1, 2].map(|k| number(84 + 50 * t + 12 + 12 * v + 4 * k));
            let (a, b, c) = (p(0), p(1), p(2));
            (a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0
        })
        .sum::<f64>()
        .abs()
}

/// The larger side of what a DXF file draws on the layer its outline is on.
fn dxf_length(text: &str) -> f64 {
    let sheet = runmat_design_tools::exchange::dxf::read(text).expect("the DXF opens");
    let mut low = [f64::INFINITY; 2];
    let mut high = [f64::NEG_INFINITY; 2];
    let mut add = |p: [f64; 2]| {
        for k in 0..2 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    };
    for entity in &sheet.entities {
        match &entity.shape {
            Shape::Line { a, b } if entity.layer == "OUTLINE" => {
                add(*a);
                add(*b);
            }
            Shape::Polyline { points, .. } if entity.layer == "OUTLINE" => {
                points.iter().copied().for_each(&mut add)
            }
            _ => {}
        }
    }
    assert!(low[0].is_finite(), "no outline in the DXF: {sheet:?}");
    (high[0] - low[0]).max(high[1] - low[1])
}

/// The volume in mm³ each way of reading the part gives, by name.
fn volumes(files: &Files) -> Vec<(String, f64)> {
    let mut out: Vec<(String, f64)> = Vec::new();
    let mut add = |name: &str, ask: &(dyn Fn() -> f64 + Sync)| out.push((name.into(), fresh(ask)));
    for (what, path) in [("part", PART), ("assembly", RIG)] {
        add(&format!("mass properties, {what}"), &|| {
            let out = command(
                "analyze",
                path,
                files,
                "evaluate.mass-properties",
                json!({}),
            );
            let volume = out["data"]["parts"][0]["volume"].as_f64();
            volume.unwrap_or_else(|| panic!("no volume: {out}")) * 1e9
        });
        add(&format!("STEP, {what}"), &|| {
            let out = command(
                "export",
                path,
                files,
                "manage.export",
                json!({ "format": "step_ap242" }),
            );
            step_volume(&bytes(&out))
        });
        add(&format!("STL, {what}"), &|| {
            let values = json!({ "format": "stl", "resolution": "fine" });
            stl_volume(&bytes(&command(
                "export",
                path,
                files,
                "manage.export",
                values,
            )))
        });
        add(&format!("STEP by the Agent's tool, {what}"), &|| {
            let input = json!({ "path": path, "format": "step" }).to_string();
            let out = call(
                "designTool",
                &["design.export", &input, &json!(files).to_string()],
            );
            step_volume(&written_by_the_tool(&out))
        });
        add(&format!("study in the app, {what}"), &|| {
            let out = call(
                "studyGeometry",
                &[path, &files[path], &json!(files).to_string()],
            );
            step_volume(
                out["step"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{out}"))
                    .as_bytes(),
            )
        });
        add(&format!("study on the command line, {what}"), &|| {
            let study = runmat_cad_wasm::exchange::study::study_geometry(path, files, None);
            step_volume(&study.expect("the study's geometry"))
        });
    }
    out
}

/// What the 3D view draws of `path`.
fn drawn(path: &str, files: &Files) -> Value {
    let out = call(
        "compile",
        &[path, &files[path], &json!(files).to_string(), "{}"],
    );
    out["display"]["data"].clone()
}

#[test]
fn every_output_has_the_thickness_of_the_gauge_table() {
    let gauged = gauged();
    // The table's row written in the part, with no table.
    let written = project(
        sheet("")
            .replace(
                "thickness = 2 mm, bend_radius = 2 mm",
                "thickness = 3 mm, bend_radius = 4 mm",
            )
            .replace("k = 0.44", "k = 0.4"),
    );
    let (want, plain) = (volume(3.0, 4.0), volume(2.0, 2.0));
    let module = gauged_by_a_module();
    let mut wrong = Vec::new();
    for (sheet, files) in [
        ("a table file", &gauged),
        ("a module's table", &module),
        ("3 mm written", &written),
    ] {
        for (output, got) in volumes(files) {
            if (got - want).abs() > want * 2e-3 {
                wrong.push(format!("{sheet}, {output}: {got:.1} mm³"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "a 3 mm sheet is {want:.1} mm³ and a 2 mm one {plain:.1} mm³:\n{}",
        wrong.join("\n")
    );
    let thinnest = fresh(|| {
        let out = command(
            "analyze",
            PART,
            &gauged,
            "evaluate.thickness",
            json!({ "target": 2.5 }),
        );
        let faces = out["data"]["faces"].as_array().expect("faces").clone();
        let least = |f: &Value| f["min"].as_f64();
        faces.iter().filter_map(least).fold(f64::INFINITY, f64::min) * 1e3
    });
    assert!(
        (thinnest - 3.0).abs() < 1e-3,
        "measured {thinnest} mm thick"
    );
    // The 3D view draws the same meshes from the table as from the numbers.
    let bodies = |files: &Files| fresh(|| drawn(PART, files)["bodies"].clone());
    assert!(bodies(&gauged).is_array());
    assert!(bodies(&gauged) == bodies(&written), "the 3D view");
}

/// The flat pattern's length in the 3D view's bend data, the drawing and the DXF file.
fn flat_lengths(files: &Files) -> Vec<(&'static str, f64)> {
    let spread = |points: Vec<[f64; 2]>| {
        (0..2)
            .map(|k| {
                let of = points.iter().map(|p| p[k]);
                of.clone().fold(f64::NEG_INFINITY, f64::max) - of.fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max)
    };
    let dxf = fresh(|| {
        let input = json!({ "path": PART, "format": "dxf" }).to_string();
        let out = call(
            "designTool",
            &["design.export", &input, &json!(files).to_string()],
        );
        dxf_length(&String::from_utf8(written_by_the_tool(&out)).unwrap())
    });
    let drawing = fresh(|| {
        let out = call(
            "compile",
            &[DRAWING, &files[DRAWING], &json!(files).to_string(), "{}"],
        );
        let flat = &out["projection"]["data"]["hlr"]["flat"]["flat"];
        let points: Vec<[f64; 2]> = flat["outline"]
            .as_array()
            .unwrap_or_else(|| panic!("no flat view: {out}"))
            .iter()
            .flat_map(|l| l.as_array().cloned().unwrap_or_default())
            .filter_map(|c| Some([c["start"][0].as_f64()?, c["start"][1].as_f64()?]))
            .collect();
        spread(points)
    });
    // One of the flat sheet's faces, whose vertices span it.
    let view = fresh(|| {
        let part = drawn(PART, files);
        let bodies = part["bodies"].as_array().expect("bodies");
        let flat = bodies.iter().find(|b| b["flat_pattern"] == true);
        let flat = flat.expect("a flat pattern in the view");
        let ends = numbers(&flat["faces"][0]["positions"]);
        assert!(!ends.is_empty(), "{flat}");
        let spans = |k: usize| {
            let of = ends.iter().skip(k).step_by(3);
            of.clone().fold(f64::NEG_INFINITY, |a, b| a.max(*b))
                - of.fold(f64::INFINITY, |a, b| a.min(*b))
        };
        (0..3).map(spans).fold(0.0, f64::max) * 1e3
    });
    vec![("3D view", view), ("drawing", drawing), ("DXF", dxf)]
}

/// The numbers of a mesh array in the display's JSON: a list, or the base64 of its floats.
fn numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::String(data) => base64::engine::general_purpose::STANDARD
            .decode(data)
            .expect("base64")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
            .collect(),
        list => list
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect(),
    }
}

#[test]
fn the_flat_length_follows_the_bend_table_file() {
    // Legs of 26 and 46 mm (each less thickness and radius) and the bend's allowance: 9 mm in the
    // table, π/2 (2 + 0.44 × 2) mm by the part's own K-factor.
    let table = project(sheet(
        "    sheet_metal = { bend_table = \"tables/b.csv\" }\n",
    ));
    let check = |files: &Files, want: f64| {
        let wrong: Vec<String> = flat_lengths(files)
            .into_iter()
            .filter(|(_, l)| (l - want).abs() > 1e-3)
            .map(|(name, l)| format!("{name}: {l:.3} mm"))
            .collect();
        assert!(wrong.is_empty(), "want {want:.3} mm:\n{}", wrong.join("\n"));
    };
    check(
        &project(sheet("")),
        72.0 + std::f64::consts::FRAC_PI_2 * 2.88,
    );
    check(&table, 81.0);
}

/// A part whose feature is a library file of the project weighs and exports as it is drawn.
#[test]
fn every_output_has_the_feature_of_a_library_file() {
    let part = "part sheet {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 20 mm)\n    }\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n    feature pin = library(def = \"library/pin.part\")\n}\n";
    let pin = "part pin {\n    sketch s on origin.xy {\n        c = circle(center = [50 mm, 30 mm], radius = 6 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 20 mm)\n}\n";
    let mut files = project(part.to_owned());
    files.insert("/p/library/pin.part".to_owned(), pin.to_owned());
    let want = std::f64::consts::PI * (20.0 * 20.0 * 5.0 + 6.0 * 6.0 * 20.0);
    let wrong: Vec<String> = volumes(&files)
        .into_iter()
        .filter(|(_, v)| (v - want).abs() > want * 5e-3)
        .map(|(name, v)| format!("{name}: {v:.1} mm³"))
        .collect();
    assert!(
        wrong.is_empty(),
        "want {want:.1} mm³:\n{}",
        wrong.join("\n")
    );
}
