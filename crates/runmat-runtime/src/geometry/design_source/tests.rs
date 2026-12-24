use super::*;

struct Memory(BTreeMap<PathBuf, Vec<u8>>);

#[test]
fn gathering_follows_named_parts_and_their_imports_only() {
    let mut view = BTreeMap::new();
    let mut put = |path: &str, text: &str| {
        view.insert(PathBuf::from(path), text.as_bytes().to_vec());
    };
    put(
        "/p/sim/study.assembly",
        "import { arm } from \"../mech/arm\"\n\nassembly study {\n    instance arm : arm\n}\n",
    );
    put(
        "/p/mech/arm/arm.part",
        "part arm {\n    feature s = import(source = \"./arm.step\", digest = arm_step)\n}\n",
    );
    put("/p/mech/arm/arm.step", "ISO-10303-21;");
    put("/p/elsewhere/unrelated.part", "runmat 0.7\n");
    put("/p/mech/arm/notes.md", "not a design file");
    let memory = Memory(view);
    let files = gather(
        "/p/sim/study.assembly",
        CapturedDesignFiles(&memory.0)
            .read("/p/sim/study.assembly")
            .unwrap(),
        &CapturedDesignFiles(&memory.0),
    );
    assert!(
        files.contains_key("/p/mech/arm/arm.part"),
        "{:?}",
        files.keys()
    );
    assert!(
        files.contains_key("/p/mech/arm/arm.step"),
        "{:?}",
        files.keys()
    );
    assert!(!files.contains_key("/p/elsewhere/unrelated.part"));
    assert!(!files.contains_key("/p/mech/arm/notes.md"));
}

/// The project material module the fixture parts import their material from.
#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
const MATERIALS: &str = "material aluminum_6061 = { mass_density = 2700 kg/m^3 }\n";

#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
#[test]
fn a_part_evaluates_once_into_deterministic_named_exact_geometry() {
    let part = |height: &str| {
        format!(
                "import {{ aluminum_6061 }} from \"./materials.module\"\n\npart puck {{\n    feature base = plane.offset(base = origin.xy, distance = 0 mm)\n    sketch s on plane.base {{\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }}\n    feature puck = extrude(profile = sketch.s, distance = {height})\n    region top : face = {{ select = [feature.puck.face.end], expect = exactly_one }}\n    output puck = {{ body = feature.puck.body, material = aluminum_6061 }}\n}}\n"
            )
    };
    let view = |height: &str| {
        BTreeMap::from([
            (PathBuf::from("/p/sim/puck.part"), part(height).into_bytes()),
            (
                PathBuf::from("/p/sim/materials.module"),
                MATERIALS.as_bytes().to_vec(),
            ),
        ])
    };
    let path = Path::new("/p/sim/puck.part");
    let first = design_geometry(path, None, &CapturedDesignFiles(&view("13 mm"))).unwrap();
    let text = String::from_utf8(first.clone()).unwrap();
    assert!(
        text.contains("ADVANCED_FACE('top'"),
        "the region names its face"
    );
    assert!(text.contains("PRODUCT('puck'"), "the output names its body");
    assert!(
        text.contains("sources sha256:"),
        "the header names the source closure"
    );
    // The same sources give the same bytes; a dimension edit gives different ones.
    let again = design_geometry(path, None, &CapturedDesignFiles(&view("13 mm"))).unwrap();
    assert_eq!(first, again);
    let taller = design_geometry(path, None, &CapturedDesignFiles(&view("14 mm"))).unwrap();
    assert_ne!(first, taller);
    // A different process-level cache entry still writes the same bytes.
    let fresh = super::kernel_free_bytes_for_test(path, &view("13 mm"));
    assert_eq!(first, fresh);
    let inspected = runmat_geometry_io::detect_geometry_format("puck.part", &first);
    assert_eq!(inspected, runmat_geometry_io::GeometryFormat::Step);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
#[test]
fn an_assemblys_occurrences_qualify_their_published_region_names_by_path() {
    let puck = "import { aluminum_6061 } from \"./materials.module\"\n\npart puck {\n    feature base = plane.offset(base = origin.xy, distance = 0 mm)\n    sketch s on plane.base {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    region top : face = { select = [feature.puck.face.end], expect = exactly_one }\n    output puck = { body = feature.puck.body, material = aluminum_6061 }\n}\n";
    let stack = "import { puck } from \".\"\n\nassembly stack {\n    instance lower : puck\n    instance upper : puck = {\n        placement = offset(translation = [0 mm, 0 mm, 20 mm])\n    }\n}\n";
    let view = BTreeMap::from([
        (PathBuf::from("/p/sim/puck.part"), puck.as_bytes().to_vec()),
        (
            PathBuf::from("/p/sim/materials.module"),
            MATERIALS.as_bytes().to_vec(),
        ),
        (
            PathBuf::from("/p/sim/stack.assembly"),
            stack.as_bytes().to_vec(),
        ),
    ]);
    let path = Path::new("/p/sim/stack.assembly");
    let bytes = design_geometry(path, None, &CapturedDesignFiles(&view)).unwrap();
    // Another write in this process gives the same bytes: the writer's occurrence ids come
    // from a process-wide counter, and a study's check and its preview each regenerate.
    assert_eq!(super::kernel_free_bytes_for_test(path, &view), bytes);
    assert_eq!(super::kernel_free_bytes_for_test(path, &view), bytes);
    // Both import routes qualify names: occurrence by occurrence, and joined into one shape
    // for `interfaces = shared`.
    for shared in [false, true] {
        let mut options = runmat_geometry_io::ExactCadImportOptions::default();
        options.analysis.healing.shared_interfaces = shared;
        let imported = runmat_geometry_io::import_exact_cad(
            "stack.assembly",
            &bytes,
            runmat_geometry_io::GeometryFormat::Step,
            &options,
            &runmat_geometry_io::GeometryImportContext::new(),
        )
        .unwrap();
        let face = runmat_geometry_core::GeometryRegionRole::Face;
        let both = imported.entities_named(face, "top").unwrap();
        let lower = imported.entities_named(face, "lower/top").unwrap();
        let upper = imported.entities_named(face, "upper/top").unwrap();
        assert_eq!(
            both.len(),
            2,
            "both occurrences publish `top` (shared {shared})"
        );
        assert_eq!((lower.len(), upper.len()), (1, 1), "shared {shared}");
        assert_ne!(lower, upper);
        assert!(
            imported.entities_named(face, "stack/lower/top").is_err()
                || imported
                    .entities_named(face, "stack/lower/top")
                    .unwrap()
                    .is_empty(),
            "the top-level assembly is not part of the path"
        );
        // The authored name stays first, so displays keep showing it.
        assert_eq!(imported.entity_names[&lower[0]][0], "top");
    }
}

/// A nested assembly gives the same geometry from a Windows folder as from `/`.
#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
#[test]
fn a_nested_assembly_evaluates_from_a_windows_folder() {
    let part = r#"part puck {
    sketch s on origin.xy {
        c = circle(center = [0 mm, 0 mm], radius = 7 mm)
    }
    feature puck = extrude(profile = sketch.s, distance = 5 mm)
    region top : face = { select = [feature.puck.face.end], expect = exactly_one }
    output puck = { body = feature.puck.body }
}
"#;
    let tray = r#"import { puck } from "./puck.part"
assembly tray {
    instance disc : puck = {
        placement = offset(translation = [0 mm, 25 mm, 0 mm])
    }
}
"#;
    let rack = r#"import { tray } from "./tray.assembly"
assembly rack {
    instance shelf : tray = {
        placement = offset(translation = [100 mm, 0 mm, 0 mm])
    }
}
"#;
    for root in ["/p", "C:/p"] {
        let view = BTreeMap::from([
            (
                PathBuf::from(format!("{root}/puck.part")),
                part.as_bytes().to_vec(),
            ),
            (
                PathBuf::from(format!("{root}/tray.assembly")),
                tray.as_bytes().to_vec(),
            ),
            (
                PathBuf::from(format!("{root}/rack.assembly")),
                rack.as_bytes().to_vec(),
            ),
        ]);
        for file in ["tray.assembly", "rack.assembly"] {
            let path = PathBuf::from(format!("{root}/{file}"));
            let result = design_geometry(&path, None, &CapturedDesignFiles(&view));
            assert!(result.is_ok(), "{root}/{file}: {:?}", result.err());
        }
    }
}

/// `simulate.region` writes the region into the part; the part's study geometry names the
/// region's face, and a study that reads the part and selects the region by name checks.
#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
#[test]
fn a_region_the_region_command_writes_resolves_in_a_study_check() {
    let puck = "import { aluminum_6061 } from \"./materials.module\"\n\npart puck {\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    output puck = { body = feature.puck.body, material = aluminum_6061 }\n}\n";
    let mut part = puck.to_string();
    for (name, face) in [("mount", "start"), ("top", "end")] {
        let request = serde_json::json!({ "command": "simulate.region", "values": { "name": name, "kind": "face", "select": [format!("feature.puck.face.{face}")], "expect": "exactly_one" } });
        let out: serde_json::Value = serde_json::from_str(&runmat_cad_wasm::edit::edit_json(
            "/p/puck.part",
            &part,
            &runmat_cad_wasm::runtime::Files::new(),
            &request.to_string(),
        ))
        .unwrap();
        assert_eq!(out["ok"], true, "{out}");
        part = out["files"][0]["text"].as_str().unwrap().to_owned();
    }
    let study = |mount: &str| {
        format!(
                "import {{ puck }} from \"./puck.part\"\n\ngeometry puck {{\n    design = puck\n    region body : solid {{ select name \"puck\"; expect exactly_one }}\n    region mount : face {{ select name \"{mount}\"; expect exactly_one }}\n    region top : face {{ select name \"top\"; expect exactly_one }}\n}}\n\nmesh puck on geometry.puck {{\n    tetrahedra {{\n        order = linear\n        target_size = 2 mm\n    }}\n}}\n\nmaterial aluminum {{\n    mass_density = 2700 kg/m^3\n    elastic {{\n        youngs_modulus = 69 GPa\n        poisson_ratio = 0.33\n    }}\n}}\n\nmodel pressed {{\n    assign material.aluminum to geometry.puck.region.body\n    constraint seat {{\n        structural.fixed {{ target = geometry.puck.region.mount }}\n    }}\n    load press {{\n        traction on geometry.puck.region.top = [0, 0, -1000000] Pa\n    }}\n    load_case service {{ include load.press }}\n}}\n\nstudy pressed {{\n    geometry = geometry.puck\n    mesh = mesh.puck\n    model = model.pressed\n    analysis static {{ structural static {{}} }}\n    output displacement = analysis.static.field.node.displacement\n}}\n"
            )
    };
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("puck.part"), &part).unwrap();
    std::fs::write(dir.path().join("materials.module"), MATERIALS).unwrap();
    std::fs::write(dir.path().join("pressed.fea"), study("mount")).unwrap();
    crate::analysis::check_fea_path(&dir.path().join("pressed.fea"))
        .expect("the authored regions resolve");
    // The study geometry carries each region as a named face, the name `select name` reads.
    let step = read_design_geometry(&dir.path().join("puck.part")).unwrap();
    let text = String::from_utf8_lossy(&step);
    assert!(
        text.contains("ADVANCED_FACE('mount'"),
        "the mount region names its face"
    );
    assert!(
        text.contains("ADVANCED_FACE('top'"),
        "the top region names its face"
    );
}

/// A study of a part checks `select name` against the regions the part publishes: a name
/// the part does not carry is refused with the names it does carry.
#[cfg(all(not(target_arch = "wasm32"), feature = "occt-native"))]
#[test]
fn a_study_refuses_a_region_name_the_part_does_not_publish() {
    let part = "import { aluminum_6061 } from \"./materials.module\"\n\npart puck {\n    feature base = plane.offset(base = origin.xy, distance = 0 mm)\n    sketch s on plane.base {\n        c = circle(center = [0 mm, 0 mm], radius = 7 mm)\n    }\n    feature puck = extrude(profile = sketch.s, distance = 5 mm)\n    region top : face = { select = [feature.puck.face.end], expect = exactly_one }\n    region mount : face = { select = [feature.puck.face.start], expect = exactly_one }\n    output puck = { body = feature.puck.body, material = aluminum_6061 }\n}\n";
    let _filesystem = runmat_filesystem::provider_override_lock();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("puck.part"), part).unwrap();
    std::fs::write(dir.path().join("materials.module"), MATERIALS).unwrap();
    let check = |name: &str| {
        crate::analysis::check_fea_source_in_root(
                dir.path(),
                &dir.path().join("pressed.fea"),
                format!("import {{ puck }} from \"./puck.part\"\n\ngeometry puck {{ design = puck\n    region pressed : face {{ select name \"{name}\"; expect exactly_one }}\n}}\n"),
            )
            .unwrap()
    };
    let refused = check("mounting");
    let messages = refused
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.message.as_str())
        .collect::<Vec<_>>();
    assert!(
        messages
            .iter()
            .any(|message| message.contains("selects face name \"mounting\"")
                && message.contains("named faces: ")
                && message.contains("\"mount\"")
                && message.contains("\"top\"")
                && !message.contains("feature.")),
        "{messages:#?}"
    );
    let admitted = check("mount");
    assert!(
        !admitted
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.contains("\"mount\"")),
        "{:#?}",
        admitted.diagnostics
    );
}

#[test]
fn only_parts_and_assemblies_are_design_geometry() {
    assert!(is_design_geometry("sim/arm.part"));
    assert!(is_design_geometry("sim/arm_study.assembly"));
    assert!(!is_design_geometry("sim/geometry/arm_study.step"));
    assert!(!is_design_geometry("sim/board.circuit.layout"));
}
