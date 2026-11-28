//! Every feature in the repository's part files reopens in the command that makes it, and
//! confirming that form unchanged writes the feature as it was, in place.

use super::feature_form;
use crate::edit::edit_json;
use crate::runtime::Files;
use runmat_cad::model::FeatureKind;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn part_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if path.is_dir() {
            if name != "target" && name != "node_modules" && !name.starts_with('.') {
                part_files(&path, out);
            }
        } else if name.ends_with(".part") {
            out.push(path);
        }
    }
}

/// The crates folder, plus the examples checkout when `RUNMAT_EXAMPLES_DIR` names it.
fn corpus() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    part_files(&crates, &mut out);
    if let Ok(examples) = std::env::var("RUNMAT_EXAMPLES_DIR") {
        part_files(Path::new(&examples), &mut out);
    }
    out.sort();
    out
}

/// A corpus file's path under the crates folder (`runmat-cad/tests/corpus/features.part`).
fn crates_relative(file: &Path) -> String {
    let text = file.to_string_lossy().replace("/wasm/../../", "/../");
    let at = text.find("/crates/").map_or(0, |i| i + "/crates/".len());
    let rest = &text[at..];
    rest.strip_prefix("runmat-cad/../")
        .unwrap_or(rest)
        .to_owned()
}

/// What Edit then Confirm does to feature `id`: `Ok(())` when it reads as before.
fn round_trip(path: &str, text: &str, id: &str, kind: &FeatureKind) -> Result<(), String> {
    let form = feature_form(path, text, id).map_err(|e| e.to_string())?;
    let request = json!({ "command": form.command, "values": form.values, "replace": format!("feature:{id}") });
    let out: Value =
        serde_json::from_str(&edit_json(path, text, &Files::new(), &request.to_string())).unwrap();
    if out["ok"] != true {
        return Err(format!("{}: {}", form.command, out["message"]));
    }
    let after = out["files"]
        .as_array()
        .and_then(|f| f.iter().find(|c| c["path"] == path))
        .and_then(|c| c["text"].as_str())
        .unwrap_or(text);
    let parsed = runmat_cad::syntax::parse_part(path, after);
    let document = parsed.document.ok_or("the edited part doesn't parse")?;
    let ids: Vec<&str> = document.features.iter().map(|f| f.id.0.as_str()).collect();
    let feature = document
        .features
        .iter()
        .find(|f| f.id.0 == id)
        .ok_or_else(|| format!("{}: `{id}` is gone ({ids:?})", form.command))?;
    if feature.kind != *kind {
        return Err(format!("{}: `{id}` changed", form.command));
    }
    let before = runmat_cad::syntax::parse_part(path, text)
        .document
        .map(|d| d.features.len())
        .unwrap_or_default();
    if document.features.len() != before {
        return Err(format!("{}: the feature count changed", form.command));
    }
    Ok(())
}

/// Features whose inputs the creating form can't hold yet, so Edit opens Properties on them:
/// written by hand in forms the panels don't offer (a plane through coordinate points, keyed
/// pattern skips, a hole's standard sizes typed in other units, imports, a library feature,
/// sheet-metal and weldment groups, surfaces made by commands with other fields). Each is
/// `<kind> <path under crates>#<feature>`. The test fails when one of them starts to round-trip
/// (take it off) or another feature stops. A listed feature that round-trips in one run and not
/// the next (the search's budget) is not reported as fixed.
const PROPERTIES_ONLY: &[&str] = &[
    "axis runmat-cad/tests/corpus/features.part#cax",
    "axis runmat-cad/tests/corpus/features.part#gaxis",
    "axis runmat-cad/wasm/tests/drone/mechanical/arm/arm.part#pad_axis",
    "draft runmat-cad/tests/corpus/features.part#dr_1",
    "extrude runmat-cad/tests/corpus/features.part#body",
    "face_fillet runmat-cad/tests/corpus/features.part#ff",
    "fillet runmat-cad/tests/corpus/features.part#vr",
    "full_round runmat-cad/tests/corpus/features.part#fr",
    "hole runmat-cad/tests/corpus/features.part#bolt",
    "hole runmat-cad/tests/corpus/features.part#cb",
    "hole runmat-cad/tests/corpus/features.part#cb_renamed",
    "hole runmat-cad/tests/corpus/features.part#cs",
    "hole runmat-cad/tests/corpus/features.part#cs_renamed",
    "hole runmat-cad/tests/corpus/features.part#p",
    "hole runmat-cad/tests/corpus/features.part#slot",
    "hole runmat-cad/tests/fixtures/showcase/angle_bracket.part#mount",
    "hole runmat-cad/wasm/tests/drone/mechanical/arm/arm.part#motor_holes",
    "hole runmat-cad/wasm/tests/sim/hydraulic-manifold/manifold.part#bolts",
    "import runmat-cad/tests/corpus/features.part#step",
    "import runmat-cad/wasm/tests/drone/simulation/landing_skid_half.part#skid",
    "library runmat-cad/tests/corpus/features.part#boss1",
    "mate_connector runmat-cad/tests/corpus/features.part#mc",
    "mold runmat-cad/tests/corpus/features.part#draft_check",
    "mold runmat-cad/tests/corpus/features.part#shrink",
    "pattern runmat-cad/tests/corpus/features.part#copies",
    "pattern runmat-cad/tests/corpus/features.part#pat_1",
    "pattern runmat-cad/tests/corpus/features.part#pat_2",
    "pattern runmat-cad/tests/corpus/features.part#pat_3",
    "plane runmat-cad/tests/corpus/features.part#slope",
    "plane runmat-cad/tests/corpus/features.part#tilted",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/battery.part#rear_left_notch_seat",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/battery.part#rear_right_notch_seat",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/body_bottom.part#front_left_seat_plane",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/body_bottom.part#front_right_seat_plane",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/body_bottom.part#rear_left_seat_plane",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/body_bottom.part#rear_right_seat_plane",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/body_top.part#front_left_seat_plane",
    "plane runmat-cad/wasm/tests/drone/mechanical/body/body_top.part#front_right_seat_plane",
    "sheet_metal runmat-geometry/wasm-host/tests/fixtures/drawings/vent_cover.part#back",
    "sheet_metal runmat-geometry/wasm-host/tests/fixtures/drawings/vent_cover.part#dimple",
    "sheet_metal runmat-geometry/wasm-host/tests/fixtures/drawings/vent_cover.part#front",
    "sheet_metal runmat-geometry/wasm-host/tests/fixtures/drawings/vent_cover.part#louver1",
    "sheet_metal runmat-geometry/wasm-host/tests/fixtures/drawings/vent_cover.part#louver2",
    "sheet_metal runmat-geometry/wasm-host/tests/fixtures/drawings/vent_cover.part#louver3",
    "sheet_metal runmat-geometry/wasm-host/tests/fixtures/drawings/vent_cover.part#side",
    "surface runmat-cad/tests/corpus/features.part#skin",
    "surface runmat-cad/tests/corpus/features.part#skin_1",
    "thread runmat-cad/tests/corpus/features.part#m6_thread",
    "weldment runmat-cad/tests/corpus/features.part#members",
    "weldment runmat-cad/wasm/tests/drone/mechanical/ground/launch_stand.part#frame",
];

/// Each feature of one file that doesn't round-trip, with why.
fn file_failures(file: &Path) -> (usize, Vec<String>) {
    let text = std::fs::read_to_string(file).unwrap();
    let path = file.to_string_lossy().to_string();
    let parsed = runmat_cad::syntax::parse_part(&path, &text);
    let Some(document) = parsed.document else {
        return (0, Vec::new());
    };
    if !parsed.diagnostics.is_empty() {
        return (0, Vec::new());
    }
    let mut checked = 0;
    let mut failures = Vec::new();
    for feature in &document.features {
        // A sketch reopens in sketch mode (Edit sketch), not in a command form.
        if matches!(feature.kind, FeatureKind::Sketch(_)) {
            continue;
        }
        checked += 1;
        if let Err(why) = round_trip(&path, &text, &feature.id.0, &feature.kind) {
            let tag = serde_json::to_value(&feature.kind).unwrap()["feature"].clone();
            let near = super::closest(&path, &text, &feature.id.0);
            let line = format!(
                "{} {}#{}: {why} [{near}]",
                tag.as_str().unwrap_or_default(),
                crates_relative(file),
                feature.id.0
            );
            eprintln!("round trip: {line}");
            failures.push(line);
        }
    }
    (checked, failures)
}

/// Slow tier: about 14 minutes on 32 cores. Default runs skip it; the `design-edit-corpus` job in
/// `.github/workflows/offline-qualification.yml` runs it with `--ignored`.
#[test]
#[ignore = "slow qualification (about 14 minutes): run with --ignored"]
fn every_feature_reopens_in_its_command_and_confirms_in_place() {
    let files = corpus();
    // Each file regenerates for its picks: the files run side by side.
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(16);
    let chunks: Vec<Vec<PathBuf>> = (0..threads)
        .map(|t| files.iter().skip(t).step_by(threads).cloned().collect())
        .collect();
    let results: Vec<(usize, Vec<String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                std::thread::Builder::new()
                    .stack_size(64 << 20)
                    .spawn_scoped(scope, move || {
                        chunk.iter().fold((0, Vec::new()), |(n, mut all), file| {
                            let (k, f) = file_failures(file);
                            all.extend(f);
                            (n + k, all)
                        })
                    })
                    .unwrap()
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let checked: usize = results.iter().map(|r| r.0).sum();
    let mut failures: Vec<String> = results.into_iter().flat_map(|r| r.1).collect();
    failures.sort();
    let key = |line: &str| line.split(": ").next().unwrap_or_default().to_owned();
    let new: Vec<&String> = failures
        .iter()
        .filter(|f| !PROPERTIES_ONLY.contains(&key(f).as_str()))
        .collect();
    let fixed: Vec<&&str> = PROPERTIES_ONLY
        .iter()
        .filter(|k| !failures.iter().any(|f| key(f) == **k))
        .collect();
    // The examples checkout adds files the list doesn't name; only this repository's are held.
    let fixed: Vec<&&str> = if std::env::var("RUNMAT_EXAMPLES_DIR").is_ok() {
        Vec::new()
    } else {
        fixed.into_iter().filter(|k| !k.contains("#bolt")).collect()
    };
    assert!(
        new.is_empty() && fixed.is_empty(),
        "{} of {checked} features don't round-trip and aren't listed:\n{}\nlisted but now round-trip: {fixed:?}",
        new.len(),
        new.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn edit_changes_the_feature_in_place() {
    let text = "part plate {\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [40 mm, 0 mm])\n        l2 = line(start = [40 mm, 0 mm], end = [40 mm, 20 mm])\n        l3 = line(start = [40 mm, 20 mm], end = [0 mm, 20 mm])\n        l4 = line(start = [0 mm, 20 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = 10 mm)\n    feature round = fillet(edges = [feature.body.face.end], radius = 1 mm)\n}\n";
    let path = "/p/plate.part";
    let form = feature_form(path, text, "body").unwrap();
    assert_eq!(form.command, "part.extrude");
    assert_eq!(form.values["distance"].as_f64(), Some(10.0));
    assert_eq!(
        form.values["profile"][0]
            .as_str()
            .map(|p| p.ends_with("s1")),
        Some(true),
        "{:?}",
        form.values
    );
    let mut values = form.values.clone();
    values.insert("distance".into(), json!(12.0));
    let request = json!({ "command": form.command, "values": values, "replace": "feature:body" });
    let out: Value =
        serde_json::from_str(&edit_json(path, text, &Files::new(), &request.to_string())).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    let after = out["files"][0]["text"].as_str().unwrap();
    assert!(
        after.contains("feature body = extrude(profile = sketch.s1, distance = 12 mm)"),
        "{after}"
    );
    // Still before the fillet, and still one extrude.
    assert!(after.find("feature body").unwrap() < after.find("feature round").unwrap());
    assert_eq!(after.matches("extrude(").count(), 1, "{after}");
}

#[test]
fn an_equation_curve_reopens_with_its_equations_as_typed() {
    let path = "/p/curve.part";
    let start = "part curve {\n}\n";
    let add = json!({ "command": "part.curve-equation", "values": { "x": "cos(t) * 10 mm", "y": "sin(t) * 10 mm", "z": "t * 2 mm", "t0": 0, "t1": 6.0 } });
    let out: Value =
        serde_json::from_str(&edit_json(path, start, &Files::new(), &add.to_string())).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    let text = out["files"][0]["text"].as_str().unwrap().to_owned();
    let form = feature_form(path, &text, "equation1").unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(form.command, "part.curve-equation");
    assert_eq!(
        form.values["x"],
        json!("cos(t) * 10 mm"),
        "{:?}",
        form.values
    );
    // Confirmed unchanged, the form writes the curve as it was.
    let again =
        json!({ "command": form.command, "values": form.values, "replace": "feature:equation1" });
    let out: Value =
        serde_json::from_str(&edit_json(path, &text, &Files::new(), &again.to_string())).unwrap();
    let after = out["files"][0]["text"].as_str().unwrap_or(&text);
    assert_eq!(after, text, "{out}");
}

#[test]
fn a_structural_member_reopens_with_its_profiles_parameters() {
    let path = "/p/frame.part";
    let text = "import { S235 } from \"./materials.module\"

part frame {
    sketch layout on origin.xy {
        left = line(start = [0 mm, 60 mm], end = [0 mm, 0 mm])
        bottom = line(start = [0 mm, 0 mm], end = [100 mm, 0 mm])
    }
    sketch cross on origin.xy {
        mid = line(start = [0 mm, 30 mm], end = [100 mm, 30 mm])
    }
    feature members = weldment.structural_member(
        groups = [
            {
                sketch = layout
                segments = [left, bottom]
                profile = rect_tube(width = 20 mm, height = 30 mm, wall = 2.5 mm)
                material = S235
            },
            {
                sketch = cross
                segments = [mid]
                profile = rect_tube(width = 20 mm, height = 30 mm, wall = 2.5 mm)
                material = S235
            },
        ],
    )
}
";
    let form = feature_form(path, text, "members").unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(form.command, "weldment.structural-member");
    assert_eq!(form.values["profile"], json!("rect_tube"), "{:?}", form.values);
    assert_eq!(form.values["size"], json!("20x30x2.5"), "{:?}", form.values);
    assert_eq!(form.values["material"], json!("s235"), "{:?}", form.values);
    assert_eq!(form.values["rotation"], json!(0.0), "{:?}", form.values);
    assert_eq!(
        form.values["segments"],
        json!(["sketch.layout.left", "sketch.layout.bottom", "sketch.cross.mid"])
    );
    // Confirmed unchanged, the form writes the members as they were.
    let mut files = Files::new();
    files.insert(
        "/p/materials.module".into(),
        "material S235 = { mass_density = 7850 kg/m^3 }\n".into(),
    );
    let again =
        json!({ "command": form.command, "values": form.values, "replace": "feature:members" });
    let out: Value =
        serde_json::from_str(&edit_json(path, text, &files, &again.to_string())).unwrap();
    assert_eq!(out["ok"], true, "{out}");
    let after = out["files"][0]["text"].as_str().unwrap_or(text);
    assert_eq!(after, text, "{out}");
}
