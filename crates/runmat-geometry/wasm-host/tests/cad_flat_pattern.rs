//! A bent plate with a hole and a window, flattened on OCCT: the flat pattern's layout (what
//! drawings, DXF and DWG draw) carries the cuts at their developed places, the hole as a
//! circle.

use runmat_cad::regen::kernel::SegmentKind;
use runmat_cad_wasm::runtime::regenerate_part;

const CUT_PLATE: &str = r#"part plate_sm {
    sketch s_plate on origin.xy {
        e1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])
        e2 = line(start = [80 mm, 0 mm], end = [80 mm, 40 mm])
        e3 = line(start = [80 mm, 40 mm], end = [0 mm, 40 mm])
        e4 = line(start = [0 mm, 40 mm], end = [0 mm, 0 mm])
    }
    feature base = sheet_metal.base_flange(
        profile = sketch.s_plate,
        rules = { thickness = 2 mm, bend_radius = 3 mm, rule = k_factor(k = 0.44) },
    )
    sketch s_line on origin.xy {
        bl = line(start = [50 mm, -5 mm], end = [50 mm, 45 mm])
    }
    feature bend = sheet_metal.sketched_bend(
        face = feature.base.face.sheet(plate, ordinal = 1),
        line = [s_line, bl],
        angle = 90 deg,
        fixed = positive,
    )
    feature h = hole(
        face = feature.base.face.sheet(plate, ordinal = 1),
        at = { h1 = point(20 mm, 20 mm, 2 mm) },
        diameter = 8 mm,
        through_all = true,
    )
    sketch s_window on origin.yz {
        w1 = line(start = [15 mm, 12 mm], end = [25 mm, 12 mm])
        w2 = line(start = [25 mm, 12 mm], end = [25 mm, 22 mm])
        w3 = line(start = [25 mm, 22 mm], end = [15 mm, 22 mm])
        w4 = line(start = [15 mm, 22 mm], end = [15 mm, 12 mm])
    }
    feature window = extrude(profile = sketch.s_window, distance = 400 mm, symmetric = true, mode = cut)
    feature flat = sheet_metal.flat_pattern(fixed_face = feature.base.face.sheet(plate, ordinal = 1))
}
"#;

#[test]
fn a_cut_plates_flat_layout_draws_its_hole_and_window_where_they_develop() {
    runmat_geometry_wasm_host::cad::install_occt();
    let part = regenerate_part("/p/plate_sm.part", CUT_PLATE).expect("compiles");
    let errors: Vec<_> = part
        .result
        .diagnostics
        .diagnostics
        .iter()
        .filter(|d| d.severity == runmat_cad::diagnostics::Severity::Error)
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    let (_, layout) = runmat_cad_wasm::exchange::flat::flat_layout(&part).expect("a flat pattern");
    let segs: Vec<_> = layout.loops.iter().flatten().collect();
    // The hole: one circle, Ø8 at (20, 20) mm in the plate's frame.
    let circles: Vec<_> = segs
        .iter()
        .filter_map(|s| match s.kind {
            SegmentKind::Circle { center, radius } => Some((center, radius)),
            _ => None,
        })
        .collect();
    assert_eq!(circles.len(), 1, "{circles:?}");
    let (c, r) = circles[0];
    assert!(
        (r - 0.004).abs() < 1e-9 && (c[0] - 0.02).abs() < 1e-9 && (c[1] - 0.02).abs() < 1e-9,
        "{c:?} {r}"
    );
    // The window's sides across the strip: at the moved flat's start (50 mm + BA/2) plus their
    // height above where the flat starts (t + R = 5 mm).
    let ba = std::f64::consts::FRAC_PI_2 * (0.003 + 0.44 * 0.002);
    let start = 0.05 + ba / 2.0;
    let want = [start + 0.007, start + 0.017];
    let across: Vec<f64> = segs
        .iter()
        .filter(|s| matches!(s.kind, SegmentKind::Line) && (s.start[0] - s.end[0]).abs() < 1e-12)
        .map(|s| s.start[0])
        .filter(|x| *x > start + 1e-4 && *x < 0.08 - 1e-4)
        .collect();
    for w in want {
        assert!(
            across.iter().any(|x| (x - w).abs() < 1e-9),
            "{across:?} vs {want:?}"
        );
    }
    // The outline keeps the developed plate's extents.
    let (lo, hi) = layout.extents();
    assert!(
        (hi[0] - lo[0] - 0.08).abs() < 1e-9 && (hi[1] - lo[1] - 0.04).abs() < 1e-9,
        "{lo:?} {hi:?}"
    );
}

/// The plate with an edge flange on its side x = 80 mm and a hole, flattened.
const FLANGED_PLATE: &str = r#"part plate_sm {
    sketch s_plate on origin.xy {
        e1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])
        e2 = line(start = [80 mm, 0 mm], end = [80 mm, 40 mm])
        e3 = line(start = [80 mm, 40 mm], end = [0 mm, 40 mm])
        e4 = line(start = [0 mm, 40 mm], end = [0 mm, 0 mm])
    }
    feature base = sheet_metal.base_flange(
        profile = sketch.s_plate,
        rules = { thickness = 2 mm, bend_radius = 3 mm, rule = k_factor(k = 0.44) },
    )
    feature lip = sheet_metal.edge_flange(
        edges = [edges_between(feature.base.face.sheet(plate, ordinal = 1), feature.base.face.sheet_edge(e2))],
        length = 20 mm,
        angle = 90 deg,
        length_reference = tangent,
    )
    feature h = hole(
        face = feature.base.face.sheet(plate, ordinal = 1),
        at = { h1 = point(20 mm, 20 mm, 2 mm) },
        diameter = 8 mm,
        through_all = true,
    )
    feature flat = sheet_metal.flat_pattern(fixed_face = feature.base.face.sheet(plate, ordinal = 1))
}
"#;

const FLAT_DRAWING: &str = r#"import { plate_sm } from "."

drawing plate_flat {
    format a3 = {
        size = iso(name = A3)
        title_block = []
    }

    sheet s1 {
        format = a3
        scale = 1/1
        projection = third_angle

        view flat = flat_pattern(feature = flat, model = plate_sm, at = [150, 150] mm, display = visible_lines)
    }
}
"#;

#[test]
fn a_drawings_flat_pattern_view_carries_the_developed_sheet_and_its_bend_table() {
    runmat_geometry_wasm_host::cad::install_occt();
    let files: runmat_cad_wasm::runtime::Files = [
        ("/p/plate_sm.part".to_string(), FLANGED_PLATE.to_string()),
        (
            "/p/plate_flat.drawing".to_string(),
            FLAT_DRAWING.to_string(),
        ),
    ]
    .into_iter()
    .collect();
    let out: serde_json::Value = serde_json::from_str(&runmat_cad_wasm::drawing::compile_json(
        "/p/plate_flat.drawing",
        FLAT_DRAWING,
        &files,
    ))
    .expect("json");
    let data = &out["projection"]["data"];
    let errors: Vec<_> = data["diagnostics"]["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(out["diagnostics"].as_array().into_iter().flatten())
        .filter(|d| d["severity"] == "error")
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    let sheet = &data["hlr"]["flat"]["flat"];
    // The plate and the flange's strip, BA + 20 mm past x = 80 mm, in millimetres.
    let ba = std::f64::consts::FRAC_PI_2 * (3.0 + 0.44 * 2.0);
    let max = sheet["max"].as_array().expect("extents");
    assert!(
        (max[0].as_f64().unwrap() - (80.0 + ba + 20.0)).abs() < 1e-6,
        "{sheet}"
    );
    assert!((max[1].as_f64().unwrap() - 40.0).abs() < 1e-6, "{sheet}");
    // The hole is a circle of the outline; one bend line and one row of the bend table.
    let circles = sheet["outline"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|l| l.as_array().cloned().unwrap_or_default())
        .filter(|c| c["curve"] == "circle")
        .count();
    assert_eq!(circles, 1, "{sheet}");
    let lines = sheet["bend_lines"].as_array().expect("bend lines");
    assert_eq!(lines.len(), 1, "{sheet}");
    assert!(
        (lines[0]["start"][0].as_f64().unwrap() - (80.0 + ba / 2.0)).abs() < 1e-6,
        "{sheet}"
    );
    assert!(
        lines[0]["note"].as_str().unwrap_or("").contains("UP"),
        "{sheet}"
    );
    let table = sheet["bend_table"].as_array().expect("bend table");
    assert_eq!(table.len(), 1, "{sheet}");
    assert!(
        (table[0]["angle"].as_f64().unwrap() - 90.0).abs() < 1e-9,
        "{sheet}"
    );
}

/// The Desktop's sheet metal showcase: a vent cover with three edge flanges, rectangular
/// corner reliefs at its four flange corners, three louvers and a dimple, and its flat
/// pattern drawing with a bend table placed on the sheet.
#[test]
fn the_sheet_metal_showcase_compiles_and_draws_its_flat_pattern() {
    runmat_geometry_wasm_host::cad::install_occt();
    let part = include_str!("fixtures/drawings/vent_cover.part").to_owned();
    let drawing = include_str!("fixtures/drawings/vent_cover_flat.drawing").to_owned();
    let files: runmat_cad_wasm::runtime::Files = [
        ("/p/vent_cover.part".to_string(), part.clone()),
        ("/p/vent_cover_flat.drawing".to_string(), drawing.clone()),
    ]
    .into_iter()
    .collect();
    let compiled: serde_json::Value = serde_json::from_str(
        &runmat_cad_wasm::runtime::compile_json("/p/vent_cover.part", &part, &files),
    )
    .expect("json");
    let problems: Vec<_> = compiled["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["severity"] == "error" || d["severity"] == "warning")
        .collect();
    assert!(problems.is_empty(), "{problems:?}");
    let out: serde_json::Value = serde_json::from_str(&runmat_cad_wasm::drawing::compile_json(
        "/p/vent_cover_flat.drawing",
        &drawing,
        &files,
    ))
    .expect("json");
    let data = &out["projection"]["data"];
    let errors: Vec<_> = data["diagnostics"]["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(out["diagnostics"].as_array().into_iter().flatten())
        .filter(|d| d["severity"] == "error")
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    let sheet = &data["hlr"]["flat"]["flat"];
    // Three flanges, three bend lines and table rows. The side flange meets the back and the
    // front at two corners; each relief notch is a corner of the outline at (117, 3) mm
    // and (117, 77) mm, 3 mm inside the plate's corner.
    assert_eq!(
        sheet["bend_lines"].as_array().map(Vec::len),
        Some(3),
        "{sheet}"
    );
    assert_eq!(
        sheet["bend_table"].as_array().map(Vec::len),
        Some(3),
        "{sheet}"
    );
    let starts: Vec<(f64, f64)> = sheet["outline"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|l| l.as_array().cloned().unwrap_or_default())
        .filter_map(|c| Some((c["start"][0].as_f64()?, c["start"][1].as_f64()?)))
        .collect();
    for corner in [(117.0, 3.0), (117.0, 77.0)] {
        assert!(
            starts
                .iter()
                .any(|p| (p.0 - corner.0).abs() < 1e-6 && (p.1 - corner.1).abs() < 1e-6),
            "no relief corner at {corner:?}: {starts:?}"
        );
    }
    // The bend table is placed where the drawing says.
    let tables = data["document"]["tables"].as_array().expect("tables");
    assert_eq!(tables.len(), 1, "{tables:?}");
    assert_eq!(
        tables[0]["at"],
        serde_json::json!([20.0, 120.0]),
        "{tables:?}"
    );
}

#[test]
fn a_flat_pattern_adds_no_volume_and_no_solid_to_its_part() {
    runmat_geometry_wasm_host::cad::install_occt();
    let flat = FLANGED_PLATE
        .lines()
        .find(|line| line.contains("sheet_metal.flat_pattern("))
        .expect("the part has a flat pattern");
    let folded = FLANGED_PLATE.replace(flat, "");
    let volume = |text: &str| {
        runmat_cad_wasm::mass::part_mass("/p/plate_sm.part", text, &Default::default(), None)
            .expect("it weighs")
            .volume
            .expect("its sizes are known")
    };
    let (with_flat, without) = (volume(FLANGED_PLATE), volume(&folded));
    assert!(
        without > 0.0 && (with_flat - without).abs() < 1e-12,
        "{with_flat} with the flat pattern, {without} without"
    );
    let step = runmat_cad_wasm::exchange::part_step("/p/plate_sm.part", FLANGED_PLATE)
        .expect("it exports")
        .expect("OCCT writes STEP");
    let solids = String::from_utf8_lossy(&step)
        .matches("MANIFOLD_SOLID_BREP(")
        .count();
    assert_eq!(solids, 1);
}

const VIEWS_DRAWING: &str = r#"import { plate_sm } from "."

drawing plate_views {
    format a3 = {
        size = iso(name = A3)
        title_block = []
    }

    sheet s1 {
        format = a3
        scale = 1/1
        projection = third_angle

        view front = standard(orientation = front, model = plate_sm, at = [120, 90] mm, display = hidden_lines)
        view iso = standard(orientation = isometric, model = plate_sm, at = [260, 180] mm, display = visible_lines)
    }
}
"#;

const PAIR_ASSEMBLY: &str = r#"import { plate_sm } from "."

assembly pair {
    instance one : plate_sm
    instance two : plate_sm = {
        placement = offset(translation = [0 mm, 200 mm, 0 mm])
    }
}
"#;

#[test]
fn a_flat_pattern_draws_only_in_its_own_view_and_stays_out_of_an_assembly() {
    runmat_geometry_wasm_host::cad::install_occt();
    let flat = FLANGED_PLATE
        .lines()
        .find(|line| line.contains("sheet_metal.flat_pattern("))
        .expect("the part has a flat pattern");
    let with_part = |part: &str| -> runmat_cad_wasm::runtime::Files {
        [
            ("/p/plate_sm.part".to_string(), part.to_string()),
            ("/p/pair.assembly".to_string(), PAIR_ASSEMBLY.to_string()),
        ]
        .into_iter()
        .collect()
    };
    let views = |files: &runmat_cad_wasm::runtime::Files| {
        let out: serde_json::Value = serde_json::from_str(&runmat_cad_wasm::drawing::compile_json(
            "/p/plate_views.drawing",
            VIEWS_DRAWING,
            files,
        ))
        .expect("json");
        out["projection"]["data"]["hlr"].clone()
    };
    let (drawn, folded) = (
        with_part(FLANGED_PLATE),
        with_part(&FLANGED_PLATE.replace(flat, "")),
    );
    let (lines, want) = (views(&drawn), views(&folded));
    for view in ["front", "iso"] {
        let visible = &want[view]["visible"];
        assert!(!visible.as_array().expect("lines").is_empty(), "{view}");
        for kind in ["visible", "hidden"] {
            assert_eq!(lines[view][kind], want[view][kind], "{view} {kind}");
        }
    }
    let pair = |files| {
        let volume =
            runmat_cad_wasm::mass::assembly_mass("/p/pair.assembly", PAIR_ASSEMBLY, files, None)
                .expect("it weighs")
                .volume
                .expect("its sizes are known");
        let meshes = runmat_cad_wasm::exchange::meshes::assembly_meshes(
            "/p/pair.assembly",
            PAIR_ASSEMBLY,
            files,
            None,
        )
        .expect("it meshes");
        (volume, meshes.prototypes[0].bodies.len())
    };
    let ((volume, bodies), (folded_volume, folded_bodies)) = (pair(&drawn), pair(&folded));
    assert!(
        (volume - folded_volume).abs() < 1e-12,
        "{volume} {folded_volume}"
    );
    assert_eq!((bodies, folded_bodies), (1, 1));
}

/// The hole cuts the sheet and makes no body of its own, so this output names a body the part
/// doesn't have. What the part is made of is then every body but its flat pattern.
#[test]
fn a_part_whose_output_names_no_body_leaves_its_flat_pattern_out() {
    runmat_geometry_wasm_host::cad::install_occt();
    let part = CUT_PLATE.replace(
        "\n}\n",
        "\n    output sheet = { body = feature.h.body }\n}\n",
    );
    assert_ne!(part, CUT_PLATE);
    let flat = part
        .lines()
        .find(|line| line.contains("sheet_metal.flat_pattern("))
        .expect("the part has a flat pattern");
    let folded = part.replace(flat, "");
    let volume = |text: &str| {
        runmat_cad_wasm::mass::part_mass("/p/plate_sm.part", text, &Default::default(), None)
            .expect("it weighs")
            .volume
            .expect("its sizes are known")
    };
    let (with_flat, without) = (volume(&part), volume(&folded));
    assert!(
        without > 0.0 && (with_flat - without).abs() < 1e-12,
        "{with_flat} with the flat pattern, {without} without"
    );
    let pair = |text: &str| -> runmat_cad_wasm::runtime::Files {
        [
            ("/p/plate_sm.part".to_string(), text.to_string()),
            ("/p/pair.assembly".to_string(), PAIR_ASSEMBLY.to_string()),
        ]
        .into_iter()
        .collect()
    };
    let solids = |text: &str| {
        let step = runmat_cad_wasm::exchange::assembly_step(
            "/p/pair.assembly",
            PAIR_ASSEMBLY,
            &pair(text),
        )
        .expect("the assembly exports")
        .expect("OCCT writes STEP")
        .step;
        String::from_utf8_lossy(&step)
            .matches("MANIFOLD_SOLID_BREP(")
            .count()
    };
    assert_eq!(solids(&part), solids(&folded));
    // The output that names no body is an error of the part, so a study stops on it.
    let error =
        runmat_cad_wasm::exchange::study::study_geometry("/p/pair.assembly", &pair(&part), None)
            .expect_err("the study stops");
    assert!(
        error.contains("`plate_sm.part` doesn't regenerate"),
        "{error}"
    );
}
