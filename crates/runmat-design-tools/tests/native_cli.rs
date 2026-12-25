//! Exercise the native command consumer, including canonical workspace paths and file output.
#![cfg(feature = "occt")]

use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// The project module the plate imports its aluminum from.
const MATERIALS: &str = "material aluminum_6061 = {\n    mass_density = 2700 kg/m^3\n}\n";

const PLATE: &str = r#"import { aluminum_6061 } from "./materials.module"

part plate {
    sketch s on origin.xy {
        l1 = line(start = [0 mm, 0 mm], end = [80 mm, 0 mm])
        l2 = line(start = l1.end, end = [80 mm, 50 mm])
        l3 = line(start = l2.end, end = [0 mm, 50 mm])
        l4 = line(start = l3.end, end = l1.start)
    }
    feature body = extrude(profile = sketch.s, distance = 10 mm)
    output plate = { body = feature.body.body, material = material.aluminum_6061 }
}
"#;

const PAIR: &str = "import { plate } from \"./plate.part\"\n\nassembly pair {\n    instance lower : plate\n    instance upper : plate\n}\n";

const SHEET: &str = r#"import { plate } from "."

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
            model = plate,
            at = [130, 120] mm,
            display = hidden_lines,
        )
    }
}
"#;

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "runmat design cli {}-{nonce}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        for (name, text) in [
            ("plate.part", PLATE),
            ("pair.assembly", PAIR),
            ("sheet.drawing", SHEET),
            ("materials.module", MATERIALS),
        ] {
            std::fs::write(root.join(name), text).unwrap();
        }
        Self(std::fs::canonicalize(root).unwrap())
    }

    fn invoke(&self, args: &[&str]) -> Value {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let (ok, stdout, stderr) = runmat_cli(&args);
        assert!(
            ok,
            "{args:?}: stdout={} stderr={}",
            String::from_utf8_lossy(&stdout),
            String::from_utf8_lossy(&stderr)
        );
        serde_json::from_slice(&stdout).unwrap_or_else(|error| {
            panic!("{args:?}: {error}: {}", String::from_utf8_lossy(&stdout))
        })
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn native_check_resolves_mechanical_files_in_a_workspace_with_spaces() {
    let workspace = Workspace::new();
    let file = workspace.0.join("plate.part");
    let out = workspace.invoke(&[
        "check",
        file.to_str().unwrap(),
        "--root",
        workspace.0.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(out.as_array().unwrap().len(), 1, "{out}");
    assert_eq!(out[0]["ok"], true, "{out}");
}

#[test]
fn native_run_bom_uses_the_same_workspace_namespace() {
    let workspace = Workspace::new();
    let file = workspace.0.join("pair.assembly");
    let out = workspace.invoke(&[
        "run",
        file.to_str().unwrap(),
        "assembly.bom",
        "--root",
        workspace.0.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(out["ok"], true, "{out}");
    assert_eq!(out["kind"], "table", "{out}");
    assert_eq!(out["rows"].as_array().unwrap().len(), 1, "{out}");
    assert_eq!(out["rows"][0]["cells"][6], "2", "{out}");
    assert_eq!(std::fs::read_to_string(file).unwrap(), PAIR);
}

#[test]
fn native_run_publishes_the_canonical_single_file_export() {
    let workspace = Workspace::new();
    let file = workspace.0.join("sheet.drawing");
    let directory = workspace.0.join("exports with spaces").join("nested");
    let out = workspace.invoke(&[
        "run",
        file.to_str().unwrap(),
        "drawing.export",
        "--values",
        r#"{"format":"svg","sheets":"current","sheet":"1"}"#,
        "--root",
        workspace.0.to_str().unwrap(),
        "--out",
        directory.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(out["ok"], true, "{out}");
    let files = out["files"].as_array().unwrap();
    assert_eq!(files.len(), 1, "{out}");
    let saved =
        std::fs::read_to_string(directory.join(files[0]["name"].as_str().unwrap())).unwrap();
    assert_eq!(saved, files[0]["text"].as_str().unwrap());
    assert!(saved.contains("viewBox=\"0 0 420 297\""), "{saved}");
}

/// `runmat design export` and `run` read a part's gauge table from its folder, and write nothing
/// when it isn't there: the sheet would have the thickness written in the part's text.
#[test]
fn native_exports_stop_without_a_gauge_table() {
    const COVER: &str = "part cover {\n    sheet_metal = { gauges = \"tables/shop.csv\", gauge = \"A\" }\n    sketch s1 on origin.zx {\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = { thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) },\n    )\n    feature flat = sheet_metal.flat_pattern(fixed_face = feature.base.face.sheet(base, ordinal = 0))\n}\n";
    let workspace = Workspace::new();
    let root = workspace.0.to_str().unwrap();
    let write = |name: &str, text: &str| std::fs::write(workspace.0.join(name), text).unwrap();
    write("cover.part", COVER);
    write(
        "sheet.drawing",
        &SHEET
            .replace("{ plate }", "{ cover }")
            .replace("= plate", "= cover"),
    );
    std::fs::create_dir(workspace.0.join("tables")).unwrap();
    let table = "tables/shop.csv";
    let run = |args: &[&str]| {
        let mut args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        args[1] = workspace.0.join(&args[1]).to_str().unwrap().to_owned();
        args.extend(["--root", root, "--out", root].map(str::to_owned));
        let (ok, stdout, stderr) = runmat_cli(&args);
        let said = String::from_utf8_lossy(&stdout) + String::from_utf8_lossy(&stderr);
        (ok, said.into_owned())
    };
    let pdf = r#"{"format":"pdf"}"#;
    for args in [
        &["export", "cover.part", "--format", "step"][..],
        &["export", "cover.part", "--format", "dxf"],
        &["export", "cover.part", "--format", "stl"],
        &["export", "sheet.drawing", "--format", "pdf"],
        &["run", "sheet.drawing", "drawing.export", "--values", pdf],
    ] {
        write(
            table,
            "gauge,thickness_mm,bend_radius_mm,k_factor\nA,3,4,0.4\n",
        );
        let (ok, said) = run(args);
        assert!(ok, "{args:?}: {said}");
        std::fs::remove_file(workspace.0.join(table)).unwrap();
        let (ok, said) = run(args);
        assert!(!ok, "{args:?} went out: {said}");
        let why = "cover.part can't read tables/shop.csv. Nothing was exported.";
        assert!(said.contains(why), "{args:?}: {said}");
    }
}

/// Runs `runmat check …` or `runmat design …` in-process: whether it succeeded, its stdout and
/// its stderr.
fn runmat_cli(args: &[String]) -> (bool, Vec<u8>, Vec<u8>) {
    use runmat_design_tools::cli::{check, design, Io};
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = {
        let mut io = Io {
            out: &mut out,
            err: &mut err,
        };
        if args.first().map(String::as_str) == Some("check") {
            check(&args[1..], &mut io)
        } else {
            design(args, &mut io)
        }
    };
    (code == std::process::ExitCode::SUCCESS, out, err)
}
