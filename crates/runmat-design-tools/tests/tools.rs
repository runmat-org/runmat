//! The design tools end to end over real design files: the bracket corpus part (one broken
//! fillet by design) and the I/O board project.

use base64::Engine;
use runmat_design_tools::{call, dependencies, dependency_closure, dependency_files, Files};
use serde_json::{json, Value};

const BRACKET: &str = include_str!("../../runmat-cad/tests/corpus/documents/bracket.part");
/// The corpus's `materials.module`, which the bracket imports its aluminum from.
const MATERIALS: &str = include_str!("../../runmat-cad/tests/corpus/materials.module");
const IO_CIRCUIT: &str = include_str!("../../runmat-circuit/tests/projects/io/io.circuit");
const IO_LAYOUT: &str = include_str!("../../runmat-circuit/tests/projects/io/io.circuit.layout");
const IO_LOCK: &str = include_str!("../../runmat-circuit/tests/projects/io/io.circuit.lock");

/// The bracket in `/p` beside its materials module (the corpus keeps the module a folder up).
fn bracket() -> String {
    BRACKET.replace("\"../materials.module\"", "\"./materials.module\"")
}

fn part_files() -> Files {
    [
        ("/p/bracket.part".to_owned(), bracket()),
        ("/p/materials.module".to_owned(), MATERIALS.to_owned()),
    ]
    .into()
}

fn io_files(start: &str) -> Files {
    let all: Files = [
        ("/b/io.circuit".to_owned(), IO_CIRCUIT.to_owned()),
        ("/b/io.circuit.layout".to_owned(), IO_LAYOUT.to_owned()),
        ("/b/io.circuit.lock".to_owned(), IO_LOCK.to_owned()),
    ]
    .into();
    dependency_closure(
        start,
        &all[start],
        &all.keys().cloned().collect::<Vec<_>>(),
        |p| all.get(p).cloned(),
        64,
    )
}

fn ok(name: &str, input: Value, files: &Files) -> Value {
    match call(name, input, files) {
        Ok(v) => v,
        Err(e) => panic!("{name}: {e}"),
    }
}

/// design.check regenerates a part in the workspace's files: a depth imported from a module
/// resolves, as it does in the Desktop, and the part checks clean.
#[test]
fn check_reads_a_parts_module_imports_from_the_workspace() {
    let plate = "import { wall_t } from \"./shop.module\"\n\npart plate {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = wall_t)\n}\n";
    let files: Files = [
        ("/p/plate.part".to_owned(), plate.to_owned()),
        (
            "/p/shop.module".to_owned(),
            "input wall_t : length = 3 mm\n".to_owned(),
        ),
    ]
    .into();
    let out = ok("design.check", json!({ "path": "/p/plate.part" }), &files);
    assert_eq!(out["errors"], 0, "{out:#}");
    assert!(
        out["features"]
            .as_array()
            .is_some_and(|f| f.iter().any(|f| f["id"] == "body")),
        "{out:#}"
    );
}

/// A clamp extruded 18 mm about its mid-plane (`symmetric`) with its bore cut through all from
/// the same mid-plane sketch: an extrude goes one way from its sketch plane, so the bore stops
/// at the mid-plane and check warns at the cut. Cut both ways (`second = through_all`), or from
/// the clamp's end face, the bore goes through and check is clean.
#[test]
fn check_warns_when_a_through_cut_from_a_mid_plane_sketch_stops_partway() {
    let clamp = |bore: &str| {
        format!("part clamp {{\n    sketch s on origin.yz {{\n        l1 = line(start = [-10 mm, 0 mm], end = [10 mm, 0 mm])\n        l2 = line(start = l1.end, end = [10 mm, 20 mm])\n        l3 = line(start = l2.end, end = [-10 mm, 20 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }}\n    feature body = extrude(profile = sketch.s, distance = 18 mm, symmetric = true)\n{bore}    output clamp = {{ body = feature.body.body }}\n}}\n")
    };
    let mid = "    sketch bore_s on origin.yz {\n        c = circle(center = [0 mm, 10 mm], radius = 4 mm)\n    }\n";
    let check = |bore: String| {
        let files: Files = [("/p/clamp.part".to_owned(), clamp(&bore))].into();
        ok("design.check", json!({ "path": "/p/clamp.part" }), &files)
    };
    let warned = |out: &Value| {
        out["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["code"] == "cad.feature.cut_stops_at_sketch_plane")
            .cloned()
    };
    let one_way = check(format!(
        "{mid}    feature bore = extrude(profile = sketch.bore_s, through_all = true, mode = cut)\n"
    ));
    assert_eq!(one_way["errors"], 0, "{one_way:#}");
    let w = warned(&one_way).unwrap_or_else(|| panic!("{one_way:#}"));
    assert_eq!(w["severity"], "warning", "{w:#}");
    assert_eq!(w["subject"], "feature.bore", "{w:#}");
    assert!(
        w["message"]
            .as_str()
            .unwrap()
            .contains("Add `second = through_all` to cut both ways"),
        "{w:#}"
    );
    // Line 12 holds `feature bore = extrude(…)`.
    assert_eq!(
        w["range"]["line"], 12,
        "the warning points at the cut: {w:#}"
    );
    let both_ways = check(format!(
        "{mid}    feature bore = extrude(profile = sketch.bore_s, through_all = true, second = through_all, mode = cut)\n"
    ));
    assert_eq!(both_ways["errors"], 0, "{both_ways:#}");
    assert!(warned(&both_ways).is_none(), "{both_ways:#}");
    let from_face = check("    sketch bore_s on feature.body.face.end {\n        c = circle(center = [0 mm, 10 mm], radius = 4 mm)\n    }\n    feature bore = extrude(profile = sketch.bore_s, through_all = true, mode = cut)\n".to_owned());
    assert_eq!(from_face["errors"], 0, "{from_face:#}");
    assert!(warned(&from_face).is_none(), "{from_face:#}");
}

#[test]
fn check_reports_the_root_cause_with_the_features_it_failed_and_where() {
    let out = ok(
        "design.check",
        json!({ "path": "/p/bracket.part" }),
        &part_files(),
    );
    assert_eq!(out["kind"], "part");
    assert!(out["errors"].as_u64().unwrap() >= 1, "{out:#}");
    let root = out["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["cause"] == "root" && d["severity"] == "error")
        .unwrap_or_else(|| panic!("{out:#}"));
    assert!(
        root["failedFeatures"]
            .as_array()
            .is_some_and(|f| f.iter().any(|f| f == "round_missing")),
        "{root:#}"
    );
    let range = &root["range"];
    let line = range["line"].as_u64().unwrap() as usize;
    let source = bracket();
    let text = source.lines().nth(line - 1).unwrap();
    assert!(
        text.contains("round_missing")
            || text.contains("s1.l9")
            || source
                .lines()
                .nth(line)
                .is_some_and(|l| l.contains("s1.l9")),
        "line {line}: {text}"
    );
    let width = out["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["name"] == "width")
        .unwrap();
    assert_eq!(width["display"], "80 mm");
    assert!(out["summary"].as_str().unwrap().contains("error"));
}

#[test]
fn syntax_errors_come_back_as_diagnostics_at_their_line() {
    let files: Files = [(
        "/p/x.part".to_owned(),
        "part x {\n  feature ±\n}\n".to_owned(),
    )]
    .into();
    let out = ok("design.check", json!({ "path": "/p/x.part" }), &files);
    assert_eq!(out["ok"], false);
    assert_eq!(out["diagnostics"][0]["range"]["line"], 2, "{out:#}");
}

#[test]
fn inspect_finds_faces_by_name_and_mass_properties() {
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/bracket.part", "filter": "feature.body.face.end", "sections": ["faces", "mass", "regions"] }),
        &part_files(),
    );
    let faces = out["sections"]["faces"].as_array().unwrap();
    assert!(!faces.is_empty(), "{out:#}");
    for f in faces {
        assert!(
            f["reference"]
                .as_str()
                .unwrap()
                .contains("feature.body.face.end")
                || f["names"].to_string().contains("end")
        );
        assert!(f["area_mm2"].as_f64().unwrap() > 0.0);
    }
    // The end face is the top of the 10 mm plate: its normal is +z.
    assert!(
        faces
            .iter()
            .any(|f| (f["normal"][2].as_f64().unwrap() - 1.0).abs() < 1e-3),
        "{faces:#?}"
    );
    let mass = &out["sections"]["mass"];
    let v = mass["volume_mm3"].as_f64().unwrap();
    // 80 × 50 × 10 less the 20 × 10 pocket and the hole.
    assert!(v > 30_000.0 && v < 40_000.0, "{mass:#}");
    // The bracket's own material, aluminum at 2700 kg/m³ (not a default steel density).
    assert_eq!(mass["density"], 2700.0, "{mass:#}");
    assert_eq!(mass["density_source"], "material", "{mass:#}");
    let kg = mass["mass_kg"].as_f64().unwrap();
    assert!((kg - v * 1e-9 * 2700.0).abs() < 1e-5, "{mass:#}");
}

/// No density is assumed: a part whose material has no known density (or that has no
/// material) reports its mass, centre of mass and inertia as unknown, with a note naming the
/// part and the material it looked for. Its geometry is still measured.
#[test]
fn inspect_reports_an_unknown_materials_mass_as_unknown() {
    let unknown = bracket()
        .replace(
            "material = material.aluminum",
            "material = material.unobtainium",
        )
        .replace("import { aluminum }", "import { unobtainium }");
    assert_ne!(unknown, bracket());
    let files: Files = [
        ("/p/bracket.part".to_owned(), unknown.clone()),
        (
            "/p/materials.module".to_owned(),
            "material unobtainium = {}\n".to_owned(),
        ),
    ]
    .into();
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/bracket.part", "sections": ["mass"] }),
        &files,
    );
    let mass = &out["sections"]["mass"];
    for unknown_field in ["density", "mass_kg", "centroid_mm", "inertia_kg_mm2"] {
        assert!(mass[unknown_field].is_null(), "{unknown_field}: {mass:#}");
    }
    let reason = mass["unknown"].as_str().unwrap();
    assert!(reason.contains("material `unobtainium`"), "{reason}");
    assert!(mass["volume_mm3"].as_f64().unwrap() > 30_000.0, "{mass:#}");
    assert!(
        mass["principal_axes"][0]["moment_kg_mm2"].is_null(),
        "{mass:#}"
    );
    let notes = out["notes"].to_string();
    assert!(
        notes.contains("/p/bracket.part: mass unknown: material `unobtainium` (/p/materials.module) has no `mass_density`"),
        "{notes}"
    );
    // A `density` given to the call is used as written.
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/bracket.part", "sections": ["mass"], "density": 1000.0 }),
        &files,
    );
    assert_eq!(out["sections"]["mass"]["density"], 1000.0, "{out:#}");
    assert_eq!(
        out["sections"]["mass"]["density_source"], "input",
        "{out:#}"
    );
    // With no material at all, the reason says so.
    let bare = bracket().replace(", material = material.aluminum", "");
    assert_ne!(bare, bracket());
    let files: Files = [("/p/bracket.part".to_owned(), bare)].into();
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/bracket.part", "sections": ["mass"] }),
        &files,
    );
    assert_eq!(
        out["sections"]["mass"]["unknown"], "it has no material and no `density` property",
        "{out:#}"
    );
}

/// `set` regenerates the part with those inputs for this run: a plate's volume follows
/// w · d · t for each thickness, and the file is unchanged.
#[test]
fn inspect_set_regenerates_with_input_values_for_one_run() {
    let plate = "part plate {\n    input width : length = 80 mm\n    input depth : length = 50 mm\n    input thickness : length = 10 mm\n\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [input.width, 0 mm])\n        l2 = line(start = [input.width, 0 mm], end = [input.width, input.depth])\n        l3 = line(start = [input.width, input.depth], end = [0 mm, input.depth])\n        l4 = line(start = [0 mm, input.depth], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = input.thickness)\n}\n";
    let files: Files = [("/p/plate.part".to_string(), plate.to_string())]
        .into_iter()
        .collect();
    for t in [4.0, 6.5, 10.0] {
        let out = ok(
            "design.inspect",
            json!({ "path": "/p/plate.part", "sections": ["mass"], "set": { "thickness": format!("{t} mm") } }),
            &files,
        );
        let v = out["sections"]["mass"]["volume_mm3"].as_f64().unwrap();
        assert!((v - 80.0 * 50.0 * t).abs() < 1e-6 * v, "t = {t}: {v}");
    }
    assert_eq!(files["/p/plate.part"], plate);
    let e = call(
        "design.inspect",
        json!({ "path": "/p/plate.part", "set": { "length": "1 mm" } }),
        &files,
    )
    .unwrap_err();
    assert_eq!(e.code, "unknown_input");
    assert!(
        e.message.contains("width, depth, thickness"),
        "{}",
        e.message
    );
}

/// `design.export` takes `set` as `design.inspect` does: the exported model regenerates with
/// those inputs (an STL's top sits at each thickness), and the file is unchanged.
#[test]
fn export_set_regenerates_with_input_values_for_one_export() {
    let plate = "part plate {\n    input thickness : length = 10 mm\n\n    sketch s1 on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])\n        l2 = line(start = [80 mm, 0 mm], end = [80 mm, 50 mm])\n        l3 = line(start = [80 mm, 50 mm], end = [0 mm, 50 mm])\n        l4 = line(start = [0 mm, 50 mm], end = [0 mm, 0 mm])\n    }\n    feature body = extrude(profile = sketch.s1, distance = input.thickness)\n}\n";
    let files: Files = [("/p/plate.part".to_string(), plate.to_string())]
        .into_iter()
        .collect();
    for t in [4.0_f32, 6.5] {
        let stl = ok(
            "design.export",
            json!({ "path": "/p/plate.part", "format": "stl", "set": { "thickness": format!("{t} mm") } }),
            &files,
        );
        let b = bytes(&stl["files"][0]);
        let n = u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize;
        let top = (0..n)
            .flat_map(|i| (0..3).map(move |v| 84 + i * 50 + 12 + v * 12 + 8))
            .map(|at| f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]))
            .fold(f32::MIN, f32::max);
        assert!((top - t).abs() < 1e-3, "t = {t}: top at {top}");
    }
    assert_eq!(files["/p/plate.part"], plate);
    let e = call(
        "design.export",
        json!({ "path": "/p/plate.part", "format": "stl", "set": { "width": "1 mm" } }),
        &files,
    )
    .unwrap_err();
    assert_eq!(e.code, "unknown_input");
}

#[test]
fn propose_edit_stages_text_with_the_dimension_diff_and_a_patch_that_keeps_and_undoes_it() {
    let files = part_files();
    let next = bracket().replace(
        "input width : length = 80 mm",
        "input width : length = 90 mm",
    );
    let out = ok(
        "design.propose_edit",
        json!({ "path": "/p/bracket.part", "text": next }),
        &files,
    );
    let dims = out["diff"]["dimensions"].as_array().unwrap();
    assert!(
        dims.iter()
            .any(|d| d["name"] == "width" && d["before"] == "80 mm" && d["after"] == "90 mm"),
        "{out:#}"
    );
    let keep = &out["keep"][0];
    assert_eq!(keep["tool"], "runmat.apply_patch");
    let edit = &keep["arguments"]["edits"][0];
    let old = edit["oldText"].as_str().unwrap();
    assert_eq!(bracket().matches(old).count(), 1);
    let kept = bracket().replacen(old, edit["newText"].as_str().unwrap(), 1);
    assert_eq!(kept, next);
    let undo = &out["undo"][0]["arguments"]["edits"][0];
    let back = kept.replacen(
        undo["oldText"].as_str().unwrap(),
        undo["newText"].as_str().unwrap(),
        1,
    );
    assert_eq!(back, bracket());
}

#[test]
fn propose_edit_runs_catalog_commands_and_rejects_unknown_ones() {
    let files = part_files();
    let out = ok(
        "design.propose_edit",
        json!({ "path": "/p/bracket.part", "command": "part.suppress", "selection": ["feature:round_missing"] }),
        &files,
    );
    assert_eq!(out["files"][0]["path"], "/p/bracket.part");
    let after = out["files"][0]["text"].as_str().unwrap();
    assert_ne!(after, bracket());
    // Suppressing the broken fillet clears the error.
    assert_eq!(out["ok"], true, "{:#}", out["diagnostics"]);
    let err = call(
        "design.propose_edit",
        json!({ "path": "/p/bracket.part", "command": "part.extrudez" }),
        &files,
    )
    .unwrap_err();
    assert_eq!(err.code, "invalid_arguments");
    assert!(err.message.contains("part.extrude"), "{err}");
}

fn bytes(file: &Value) -> Vec<u8> {
    match file["encoding"].as_str() {
        Some("base64") => base64::engine::general_purpose::STANDARD
            .decode(file["content"].as_str().unwrap())
            .unwrap(),
        _ => file["content"].as_str().unwrap().as_bytes().to_vec(),
    }
}

#[cfg(feature = "occt")]
#[test]
fn a_flat_pattern_is_neither_weighed_nor_printed_with_its_part() {
    let sheet = |flat: &str| {
        format!(
            "part angle {{\n    sketch s1 on origin.zx {{\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }}\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = {{ thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) }},\n    )\n{flat}}}\n"
        )
    };
    let measured = |text: String| {
        let files: Files = [("/p/angle.part".to_string(), text)].into_iter().collect();
        let inspected = ok(
            "design.inspect",
            json!({ "path": "/p/angle.part", "sections": ["bodies", "mass"] }),
            &files,
        );
        let stl = ok(
            "design.export",
            json!({ "path": "/p/angle.part", "format": "stl" }),
            &files,
        );
        (
            inspected["sections"]["bodies"].as_array().unwrap().len(),
            inspected["sections"]["mass"]["volume_mm3"]
                .as_f64()
                .unwrap(),
            bytes(&stl["files"][0]).len(),
        )
    };
    let (bodies, volume, triangles) = measured(sheet(
        "    feature flat = sheet_metal.flat_pattern(fixed_face = feature.base.face.sheet(base, ordinal = 0))\n",
    ));
    let (_, folded_volume, folded_triangles) = measured(sheet(""));
    assert_eq!(bodies, 2, "the flat pattern is there");
    assert!(folded_volume > 0.0 && (volume - folded_volume).abs() < 1e-6);
    assert_eq!(triangles, folded_triangles);
}

#[test]
fn parts_export_as_step_stl_3mf_and_gltf() {
    let files = part_files();
    let stl = ok(
        "design.export",
        json!({ "path": "/p/bracket.part", "format": "stl" }),
        &files,
    );
    let b = bytes(&stl["files"][0]);
    let n = u32::from_le_bytes([b[80], b[81], b[82], b[83]]) as usize;
    assert!(n > 12);
    assert_eq!(b.len(), 84 + n * 50);
    let step = ok(
        "design.export",
        json!({ "path": "/p/bracket.part", "format": "step" }),
        &files,
    );
    let text = step["files"][0]["content"].as_str().unwrap();
    assert!(text.starts_with("ISO-10303-21;"));
    #[cfg(not(feature = "occt"))]
    assert!(text.contains("FACETED_BREP(") && text.contains("SI_UNIT(.MILLI.,.METRE.)"));
    #[cfg(feature = "occt")]
    {
        assert!(text.contains("MANIFOLD_SOLID_BREP"), "{text}");
        assert!(text.contains("AP242"), "{text}");
        assert!(!text.contains("FACETED_BREP("), "{text}");
    }
    assert!(text.trim_end().ends_with("END-ISO-10303-21;"));
    assert_eq!(step["files"][0]["name"], "bracket.step");
    let mf = ok(
        "design.export",
        json!({ "path": "/p/bracket.part", "format": "3mf" }),
        &files,
    );
    let z = bytes(&mf["files"][0]);
    assert_eq!(&z[..4], b"PK\x03\x04");
    assert!(String::from_utf8_lossy(&z).contains("unit=\"millimeter\""));
    let glb = ok(
        "design.export",
        json!({ "path": "/p/bracket.part", "format": "gltf" }),
        &files,
    );
    let g = bytes(&glb["files"][0]);
    assert_eq!(&g[..4], b"glTF");
    assert_eq!(
        u32::from_le_bytes([g[8], g[9], g[10], g[11]]) as usize,
        g.len()
    );
}

#[test]
fn drc_and_erc_return_structured_violations_on_the_io_board() {
    let files = io_files("/b/io.circuit.layout");
    let drc = ok(
        "design.drc",
        json!({ "path": "/b/io.circuit.layout" }),
        &files,
    );
    assert_eq!(drc["ran"], true, "{drc:#}");
    let v = drc["violations"].as_array().unwrap();
    assert!(
        !v.is_empty(),
        "the ECO scenario board carries seeded violations: {drc:#}"
    );
    for x in v {
        assert!(!x["code"].as_str().unwrap().is_empty());
        assert!(x["objects"].is_array());
        assert!(x["locationMm"].is_array(), "{x:#}");
    }
    assert!(v.iter().any(|x| x["rule"].is_string()));
    let erc = ok(
        "design.erc",
        json!({ "path": "/b/io.circuit" }),
        &io_files("/b/io.circuit"),
    );
    assert_eq!(erc["ran"], true, "{erc:#}");
    assert_eq!(erc["check"], "erc");
    let part = call(
        "design.drc",
        json!({ "path": "/p/bracket.part" }),
        &part_files(),
    )
    .unwrap_err();
    assert_eq!(part.code, "invalid_arguments");
}

#[test]
fn inspect_lists_components_nets_and_rooms() {
    let files = io_files("/b/io.circuit.layout");
    let out = ok(
        "design.inspect",
        json!({ "path": "/b/io.circuit.layout", "sections": ["components", "nets", "rooms"], "filter": "U*" }),
        &files,
    );
    let comps = out["sections"]["components"].as_array().unwrap();
    assert!(!comps.is_empty());
    assert!(
        comps
            .iter()
            .all(|c| c["designator"].as_str().unwrap().starts_with('U')),
        "{comps:#?}"
    );
    assert!(out["totals"]["nets"].as_u64().unwrap() > 0);
}

#[test]
fn circuits_export_to_kicad_and_import_back() {
    let files = io_files("/b/io.circuit");
    let out = ok(
        "design.export",
        json!({ "path": "/b/io.circuit", "format": "kicad" }),
        &files,
    );
    let names: Vec<&str> = out["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"io.kicad_sch"), "{names:?}");
    assert!(names.contains(&"io.kicad_pcb"), "{names:?}");
    let back = ok(
        "design.import",
        json!({
            "format": "kicad",
            "target": "/k/io",
            "files": out["files"].as_array().unwrap().iter().map(|f| json!({ "name": f["name"], "content": f["content"] })).collect::<Vec<_>>(),
        }),
        &Files::new(),
    );
    let paths: Vec<&str> = back["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["path"].as_str().unwrap())
        .collect();
    assert!(paths.contains(&"/k/io.circuit"), "{paths:?}");
    assert!(paths.contains(&"/k/io.circuit.layout"), "{paths:?}");
    assert!(back["keep"]
        .as_array()
        .unwrap()
        .iter()
        .all(|c| c["tool"] == "runmat.write_file"));
}

#[test]
fn step_files_import_as_a_part_that_names_them() {
    let step = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n";
    let out = ok(
        "design.import",
        json!({ "format": "step", "target": "/p/parts/housing.part", "files": [{ "name": "housing.step", "content": step }] }),
        &Files::new(),
    );
    let files = out["files"].as_array().unwrap();
    assert_eq!(files.len(), 2);
    let part = files
        .iter()
        .find(|f| f["path"] == "/p/parts/housing.part")
        .unwrap();
    assert!(part["text"]
        .as_str()
        .unwrap()
        .contains("import(source = \"housing.step\""));
    assert!(files.iter().any(|f| f["path"] == "/p/parts/housing.step"));
}

#[test]
fn a_step_file_in_the_project_imports_by_its_path_with_the_digest_computed() {
    let step = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n";
    let mut files = Files::new();
    files.insert("/p/geometry/Housing.STEP".into(), step.into());
    let out = ok(
        "design.import",
        json!({ "format": "step", "target": "/p/parts/housing.part", "source": "geometry/Housing.STEP" }),
        &files,
    );
    let written = out["files"].as_array().unwrap();
    // Only the part is written; the STEP file stays where it is.
    assert_eq!(written.len(), 1, "{written:?}");
    let text = written[0]["text"].as_str().unwrap();
    assert!(
        text.contains("import(source = \"../geometry/Housing.STEP\", digest = sha256_"),
        "{text}"
    );
    let missing = call(
        "design.import",
        json!({ "format": "step", "target": "/p/parts/h.part", "source": "geometry/none.step" }),
        &files,
    )
    .unwrap_err();
    assert_eq!(missing.code, "file_not_found");
}

#[test]
fn an_imported_part_keeps_its_file_names_capitals() {
    let step = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n";
    let mut files = Files::new();
    files.insert("/p/Housing.STEP".into(), step.into());
    let out = ok(
        "design.import",
        json!({ "format": "step", "target": "/p/Housing.part", "source": "Housing.STEP" }),
        &files,
    );
    let text = out["files"][0]["text"].as_str().unwrap();
    assert!(text.starts_with("part Housing {"), "{text}");
}

#[test]
fn every_tool_name_runs() {
    // An empty input fails on its arguments, never as an unknown tool.
    for name in runmat_design_tools::TOOL_NAMES {
        let err = runmat_design_tools::call(name, json!({}), &Files::new());
        if let Err(e) = err {
            assert_ne!(e.code, "unknown_tool", "{name}");
        }
    }
}

#[cfg(feature = "render")]
#[test]
fn render_draws_a_part_view_to_a_png() {
    let out = ok(
        "design.render",
        json!({ "path": "/p/bracket.part", "view": "isometric", "width": 640, "height": 400, "highlight": ["feature.body.face.end"] }),
        &part_files(),
    );
    let png = base64::engine::general_purpose::STANDARD
        .decode(out["pngBase64"].as_str().unwrap())
        .unwrap();
    assert_eq!(&png[1..4], b"PNG");
    assert_eq!(out["width"], 640);
    assert!(out.get("notes").is_none(), "{:#}", out["notes"]);
    assert!(out["triangles"].as_u64().unwrap() > 0);
    if let Ok(dir) = std::env::var("RUNMAT_DESIGN_RENDER_OUT") {
        for view in ["isometric", "top", "front"] {
            for theme in ["light", "dark"] {
                let out = ok(
                    "design.render",
                    json!({ "path": "/p/bracket.part", "view": view, "theme": theme, "highlight": ["feature.body.face.end"] }),
                    &part_files(),
                );
                let png = base64::engine::general_purpose::STANDARD
                    .decode(out["pngBase64"].as_str().unwrap())
                    .unwrap();
                std::fs::write(format!("{dir}/{theme}-render-bracket-{view}.png"), &png).unwrap();
            }
        }
    }
}

/// A design named by symbol needs the file that declares it, whatever that file is called:
/// `dependencies` lists the folder for a host to read, and `dependency_files` names the file.
#[test]
fn a_folder_dependency_resolves_to_the_file_declaring_the_symbol() {
    let part = |name: &str| bracket().replace("bracket", name);
    let drawing = r#"import { bracket } from "."

drawing sheet {
    format a3 = {
        size = iso(name = A3)
        title_block = [{ label = Sheet, source = sheet_number() }]
    }

    sheet s1 {
        format = a3
        scale = 1/1
        projection = third_angle

        view front = standard(
            orientation = front,
            model = bracket,
            at = [130, 120] mm,
            display = hidden_lines,
        )
    }
}
"#;
    assert!(
        bracket().contains("part bracket"),
        "the corpus part declares `part bracket`"
    );
    let all: Files = [
        ("/p/d/sheet.drawing".to_owned(), drawing.to_owned()),
        ("/p/d/bracket_v2.part".to_owned(), part("bracket")),
        ("/p/d/other.part".to_owned(), part("other")),
        // The layout's circuit, in a file not named for it, imported from the folder.
        ("/b/main.circuit".to_owned(), IO_CIRCUIT.to_owned()),
        (
            "/b/io.circuit.layout".to_owned(),
            IO_LAYOUT.replacen("from \"./io.circuit\"", "from \".\"", 1),
        ),
    ]
    .into();
    let project: Vec<String> = all.keys().cloned().collect();
    assert!(dependencies("/p/d/sheet.drawing", drawing).contains(&"/p/d/".to_owned()));
    let files = dependency_closure(
        "/p/d/sheet.drawing",
        drawing,
        &project,
        |p| all.get(p).cloned(),
        64,
    );
    assert!(
        files.contains_key("/p/d/bracket_v2.part") && files.contains_key("/p/d/other.part"),
        "the closure reads the folder: {:?}",
        files.keys()
    );
    let check = call(
        "design.check",
        json!({ "path": "/p/d/sheet.drawing" }),
        &files,
    )
    .expect("check");
    // The view resolves `part bracket` to the file that declares it. (The check is the
    // Desktop's Check drawing: a model that doesn't build on the grid test kernel is a Model
    // finding on the view, which names the file it resolved.)
    for d in check["diagnostics"].as_array().unwrap() {
        if d["severity"] == "error" {
            let message = d["message"].as_str().unwrap();
            assert!(message.contains("/p/d/bracket_v2.part"), "{check}");
        }
    }
    assert_eq!(
        dependency_files("/p/d/sheet.drawing", drawing, &files),
        ["/p/d/bracket_v2.part"]
    );
    let board = dependency_files("/b/io.circuit.layout", &all["/b/io.circuit.layout"], &all);
    assert!(board.contains(&"/b/main.circuit".to_owned()), "{board:?}");
    assert!(board.iter().all(|p| !p.ends_with('/')), "{board:?}");
}

const TUBE: &str = r#"part tube {
    sketch s on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [10 mm, 0 mm])
        l2 = line(start = l1.end, end = [10 mm, 10 mm])
        l3 = line(start = l2.end, end = [0 mm, 10 mm])
        l4 = line(start = l3.end, end = l1.start)
    }
    feature body = extrude(profile = sketch.s, distance = 200 mm)
}
"#;

#[test]
fn propose_edit_creates_a_new_part_and_an_assembly_that_places_it() {
    let files = part_files();
    let out = ok(
        "design.propose_edit",
        json!({ "path": "/p/tube.part", "text": TUBE }),
        &files,
    );
    assert_eq!(out["files"][0]["created"], true, "{out:#}");
    assert_eq!(out["keep"][0]["tool"], "runmat.write_file");
    assert_eq!(out["undo"][0]["tool"], "runmat.delete_file");
    assert_eq!(out["ok"], true, "{:#}", out["diagnostics"]);
    // Every feature of a new part is added.
    let added: Vec<&str> = out["diff"]["features"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["change"] == "added")
        .filter_map(|f| f["id"].as_str())
        .collect();
    assert!(added.contains(&"body"), "{out:#}");

    // Kept, the tube is a file an assembly can place.
    let mut kept = files.clone();
    kept.insert("/p/tube.part".into(), TUBE.into());
    let assembly = "import { tube } from \".\"\n\nassembly skid {\n    instance left : tube\n    instance right : tube = {\n        placement = offset(translation = [40 mm, 0 mm, 0 mm])\n    }\n}\n";
    let out = ok(
        "design.propose_edit",
        json!({ "path": "/p/skid.assembly", "text": assembly }),
        &kept,
    );
    assert_eq!(out["ok"], true, "{:#}", out["diagnostics"]);
    let occurrences: Vec<&str> = out["diff"]["features"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["change"] == "added")
        .filter_map(|f| f["id"].as_str())
        .collect();
    assert!(
        occurrences.contains(&"occurrence.left") && occurrences.contains(&"occurrence.right"),
        "{out:#}"
    );

    // A missing file takes its whole text: a replacement or command has nothing to apply to.
    let err = call(
        "design.propose_edit",
        json!({ "path": "/p/clamp.part", "replace": [{ "old": "a", "new": "b" }] }),
        &files,
    )
    .unwrap_err();
    assert_eq!(err.code, "file_missing");
}

#[test]
fn a_call_as_json_answers_data_or_a_coded_error() {
    let files = serde_json::to_string(&part_files()).unwrap();
    let out =
        runmat_design_tools::call_json("design.check", r#"{"path":"/p/bracket.part"}"#, &files);
    assert_eq!(out["data"]["path"], "/p/bracket.part", "{out}");
    assert_eq!(
        runmat_design_tools::call_json("design.check", "{", &files)["error"]["code"],
        "invalid_arguments"
    );
    assert_eq!(
        runmat_design_tools::call_json("design.check", r#"{"path":"/p/none.part"}"#, &files)
            ["error"]["code"],
        "file_missing"
    );
}

#[test]
fn an_assembly_reports_interference_by_name_and_mass_from_its_materials() {
    let plate = "import { aluminum_6061 } from \"./materials.module\"\n\npart plate {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])\n        l2 = line(start = l1.end, end = [80 mm, 50 mm])\n        l3 = line(start = l2.end, end = [0 mm, 50 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature body = extrude(profile = sketch.s, distance = 10 mm)\n    output plate = { body = feature.body.body, material = material.aluminum_6061 }\n}\n";
    // The upper plate sinks 5 mm into the lower one.
    let pair = "import { plate } from \".\"\n\nassembly pair {\n    instance lower : plate\n    instance upper : plate = {\n        placement = offset(translation = [0 mm, 0 mm, 5 mm])\n    }\n}\n";
    let materials = "material aluminum_6061 = {\n    mass_density = 2700 kg/m^3\n}\n";
    let files: Files = [
        ("/p/plate.part", plate),
        ("/p/pair.assembly", pair),
        ("/p/materials.module", materials),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/pair.assembly", "sections": ["interference", "mass"] }),
        &files,
    );
    // The reference kernel reports its unsupported query; OCCT measures the overlap.
    let interference = &out["sections"]["interference"];
    assert_eq!(interference["result"]["parts"], 2, "{out:#}");
    assert_plate_overlap(interference);
    // Two 40 cm³ aluminium plates: 108 g each from their material, not steel's 314 g.
    let mass = out["sections"]["mass"]["result"]["parts"]
        .as_array()
        .unwrap();
    assert_eq!(mass.len(), 2, "{out:#}");
    for part in mass {
        assert_eq!(part["density_source"], "material");
        assert!(
            (part["mass"].as_f64().unwrap() - 0.108).abs() < 1e-9,
            "{part}"
        );
    }
    // Unnamed, the costly check doesn't run.
    let all = ok(
        "design.inspect",
        json!({ "path": "/p/pair.assembly" }),
        &files,
    );
    assert!(all["sections"].get("interference").is_none(), "{all:#}");
}

/// A density override weighs every part in sub-assemblies at any depth, with parts and
/// sub-assemblies in sibling folders (`../parts/`), and none of the parts has a material.
#[test]
fn an_assembly_density_override_weighs_every_part_in_its_sub_assemblies() {
    let plate = "part plate {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])\n        l2 = line(start = l1.end, end = [80 mm, 50 mm])\n        l3 = line(start = l2.end, end = [0 mm, 50 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature body = extrude(profile = sketch.s, distance = 10 mm)\n    output plate = { body = feature.body.body }\n}\n";
    let stack = "import { plate } from \"../parts/plate.part\"\n\nassembly stack {\n    instance lower : plate\n    instance upper : plate = { placement = offset(translation = [0 mm, 0 mm, 10 mm]) }\n}\n";
    let top = "import { stack } from \"./stack.assembly\"\n\nassembly top {\n    instance left : stack\n    instance right : stack = { placement = offset(translation = [200 mm, 0 mm, 0 mm]) }\n}\n";
    let files: Files = [
        ("/p/parts/plate.part", plate),
        ("/p/assemblies/stack.assembly", stack),
        ("/p/assemblies/top.assembly", top),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .collect();
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/assemblies/top.assembly", "sections": ["mass"], "density": 1000.0 }),
        &files,
    );
    let mass = &out["sections"]["mass"];
    // Four 40 cm³ plates at 1000 kg/m³: 40 g each.
    assert_eq!(mass["parts_counted"], 4, "{out:#}");
    assert!(
        (mass["mass_kg"].as_f64().unwrap() - 0.16).abs() < 1e-9,
        "{out:#}"
    );
    let c = mass["centroid_mm"].as_array().expect("a centre of mass");
    let c: Vec<f64> = c.iter().map(|v| v.as_f64().unwrap()).collect();
    assert!((c[0] - 140.0).abs() < 1e-6, "{out:#}");
    assert!((c[1] - 25.0).abs() < 1e-6, "{out:#}");
    assert!((c[2] - 10.0).abs() < 1e-6, "{out:#}");
    assert!(mass.get("unknown").is_none(), "{out:#}");
    for part in mass["parts"].as_array().unwrap() {
        assert!(
            (part["mass_kg"].as_f64().unwrap() - 0.04).abs() < 1e-9,
            "{part}"
        );
    }

    // Nothing to weigh: the answer says why, not a silent zero.
    let empty = "assembly empty {\n}\n";
    let files: Files = [("/p/empty.assembly".to_owned(), empty.to_owned())].into();
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/empty.assembly", "sections": ["mass"], "density": 1000.0 }),
        &files,
    );
    let mass = &out["sections"]["mass"];
    assert_eq!(mass["parts_counted"], 0, "{out:#}");
    assert!(mass["mass_kg"].is_null(), "{out:#}");
    assert!(mass["centroid_mm"].is_null(), "{out:#}");
    assert!(mass["unknown"].as_str().is_some(), "{out:#}");
}

#[test]
fn an_interference_check_limited_to_a_change_checks_only_its_pairs() {
    let plate = "import { aluminum_6061 } from \"./materials.module\"\n\npart plate {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])\n        l2 = line(start = l1.end, end = [80 mm, 50 mm])\n        l3 = line(start = l2.end, end = [0 mm, 50 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature body = extrude(profile = sketch.s, distance = 10 mm)\n    output plate = { body = feature.body.body, material = material.aluminum_6061 }\n}\n";
    // lower and upper already overlap; the change adds `skid`, 500 mm away from both.
    let trio = "import { plate } from \".\"\n\nassembly trio {\n    instance lower : plate\n    instance upper : plate = {\n        placement = offset(translation = [0 mm, 0 mm, 5 mm])\n    }\n    instance skid : plate = {\n        placement = offset(translation = [500 mm, 0 mm, 0 mm])\n    }\n}\n";
    let files: Files = [("/p/plate.part", plate), ("/p/trio.assembly", trio)]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    // The change's part touches nothing: no pair is checked and the existing overlap isn't listed.
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/trio.assembly", "sections": ["interference"], "changed": ["skid"] }),
        &files,
    );
    let interference = &out["sections"]["interference"];
    assert_eq!(interference["result"]["parts"], 3, "{out:#}");
    assert_eq!(interference["result"]["candidates"], 0, "{out:#}");
    assert_eq!(
        interference["result"]["changed"],
        json!(["skid"]),
        "{out:#}"
    );
    assert!(
        interference["problems"].as_array().unwrap().is_empty(),
        "{out:#}"
    );
    assert!(
        out["notes"].as_array().unwrap().iter().any(|n| n
            .as_str()
            .unwrap()
            .contains("only the pairs skid is in were checked")),
        "{out:#}"
    );
    // Naming `upper` checks its pair with `lower`.
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/trio.assembly", "sections": ["interference"], "changed": ["upper"] }),
        &files,
    );
    assert_eq!(
        out["sections"]["interference"]["result"]["candidates"], 1,
        "{out:#}"
    );
    assert_plate_overlap(&out["sections"]["interference"]);
    // A name that matches no occurrence is an error that lists them.
    let err = runmat_design_tools::call(
        "design.inspect",
        json!({ "path": "/p/trio.assembly", "sections": ["interference"], "changed": ["tube"] }),
        &files,
    )
    .unwrap_err();
    assert!(
        err.message.contains("lower, upper, skid"),
        "{}",
        err.message
    );
}

fn assert_plate_overlap(interference: &Value) {
    #[cfg(not(feature = "occt"))]
    {
        assert!(
            interference["problems"][0]
                .as_str()
                .is_some_and(|problem| problem.contains("lower / upper")),
            "{interference:#}"
        );
        assert!(interference["result"]["overlaps"]
            .as_array()
            .unwrap()
            .is_empty());
    }
    #[cfg(feature = "occt")]
    {
        assert!(
            interference["problems"].as_array().unwrap().is_empty(),
            "{interference:#}"
        );
        let overlaps = interference["result"]["overlaps"].as_array().unwrap();
        assert_eq!(overlaps.len(), 1, "{interference:#}");
        assert_eq!(overlaps[0]["a"], "lower");
        assert_eq!(overlaps[0]["b"], "upper");
        // 80 x 50 x 5 mm of shared material.
        assert!(
            (overlaps[0]["volume_mm3"].as_f64().unwrap() - 20_000.0).abs() < 0.1,
            "{interference:#}"
        );
    }
}

#[test]
fn the_surface_section_finds_the_face_and_normal_under_a_point() {
    let plate = "part plate {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])\n        l2 = line(start = l1.end, end = [80 mm, 50 mm])\n        l3 = line(start = l2.end, end = [0 mm, 50 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature body = extrude(profile = sketch.s, distance = 10 mm)\n    output plate = { body = feature.body.body }\n}\n";
    let lifted = "import { plate } from \".\"\n\nassembly lifted {\n    instance base : plate = {\n        placement = offset(translation = [0 mm, 0 mm, 100 mm])\n    }\n}\n";
    let files: Files = [("/p/plate.part", plate), ("/p/lifted.assembly", lifted)]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    // From below, looking up: the plate's underside at z = 100 mm, facing down. Two rays in
    // one call, each answered on its own: the second misses the plate.
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/lifted.assembly", "sections": ["surface"],
        "rays": [{ "from": [40.0, 25.0, 0.0], "direction": [0.0, 0.0, 1.0] }, { "from": [200.0, 25.0, 0.0], "direction": [0.0, 0.0, 1.0] }] }),
        &files,
    );
    let rays = out["sections"]["surface"]["rays"].as_array().unwrap();
    assert_eq!(rays.len(), 2, "{out:#}");
    assert_eq!(rays[0]["from_mm"], json!([40.0, 25.0, 0.0]), "{out:#}");
    let hits = rays[0]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2, "{out:#}");
    assert_eq!(hits[0]["occurrence"], "base", "{out:#}");
    assert_eq!(hits[0]["point_mm"], json!([40.0, 25.0, 100.0]), "{out:#}");
    assert_eq!(hits[0]["normal"], json!([0.0, 0.0, -1.0]), "{out:#}");
    assert_eq!(hits[0]["distance_mm"], 100.0, "{out:#}");
    assert_eq!(hits[0]["entering"], true, "{out:#}");
    assert_eq!(hits[1]["point_mm"], json!([40.0, 25.0, 110.0]), "{out:#}");
    assert_eq!(hits[1]["entering"], false, "{out:#}");
    assert!(rays[1]["hits"].as_array().unwrap().is_empty(), "{out:#}");
    // On the part itself, and a ray that misses.
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/plate.part", "sections": ["surface"],
        "rays": [{ "from": [40.0, 25.0, 50.0], "direction": [0.0, 0.0, -1.0] }, { "from": [200.0, 25.0, 50.0], "direction": [0.0, 0.0, -1.0] }] }),
        &files,
    );
    assert_eq!(
        out["sections"]["surface"]["rays"][0]["hits"][0]["point_mm"],
        json!([40.0, 25.0, 10.0]),
        "{out:#}"
    );
    assert!(
        out["sections"]["surface"]["rays"][1]["hits"]
            .as_array()
            .unwrap()
            .is_empty(),
        "{out:#}"
    );
    // The body's own frame: its extent, and its principal axes with the long one (x) first.
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/plate.part", "sections": ["mass"] }),
        &files,
    );
    let mass = &out["sections"]["mass"];
    assert_eq!(
        mass["extent_mm"],
        json!({ "min": [0.0, 0.0, 0.0], "max": [80.0, 50.0, 10.0] }),
        "{out:#}"
    );
    assert_eq!(
        mass["principal_axes"][0]["axis"],
        json!([1.0, 0.0, 0.0]),
        "{out:#}"
    );
    assert_eq!(
        mass["principal_axes"][2]["axis"],
        json!([0.0, 0.0, 1.0]),
        "{out:#}"
    );
}

/// A connector written flat (`at`, `z`, `x` on the connector) places a fastened part: the foot's
/// origin lands on the point, its X toward the given axis (a quarter turn about Z from its start).
#[test]
fn a_flat_connector_seats_a_fastened_part_at_a_point_and_axis() {
    let plate = "part plate {\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])\n        l2 = line(start = l1.end, end = [80 mm, 50 mm])\n        l3 = line(start = l2.end, end = [0 mm, 50 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature body = extrude(profile = sketch.s, distance = 10 mm)\n    output plate = { body = feature.body.body }\n}\n";
    let rig = "import { plate } from \".\"\n\nassembly rig {\n    instance base : plate\n    instance foot : plate = {\n        fixed = false\n    }\n    connector mount = { occurrence = [{ name = base }], at = [40 mm, 25 mm, 0 mm], z = [0, 0, 1], x = [0, 1, 0] }\n    connector top = { occurrence = [{ name = foot }] }\n    mate seat = { kind = { mate = fasten }, a = mount, b = top }\n}\n";
    let files: Files = [("/p/plate.part", plate), ("/p/rig.assembly", rig)]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    let out = ok(
        "design.inspect",
        json!({ "path": "/p/rig.assembly", "sections": ["occurrences"] }),
        &files,
    );
    let foot = out["sections"]["occurrences"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["name"] == "foot")
        .cloned()
        .unwrap();
    let world = &foot["world"];
    let t: Vec<f64> = world["translation"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(
        (t[0] - 0.040).abs() < 1e-9 && (t[1] - 0.025).abs() < 1e-9 && t[2].abs() < 1e-9,
        "{foot:#}"
    );
    // Columns are the foot's axes in the world: X toward +y, Z up.
    let r = |i: usize, j: usize| world["rotation"][i][j].as_f64().unwrap();
    assert!(
        (r(1, 0) - 1.0).abs() < 1e-6 && (r(2, 2) - 1.0).abs() < 1e-6,
        "{foot:#}"
    );
    assert_eq!(foot["state"], "fully_defined", "{foot:#}");
}
