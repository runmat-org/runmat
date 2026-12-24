//! A build says which files it used: the `reads` of its answer. Every list is held to one rule: a
//! project with only the listed files gives the same answer.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

type Files = BTreeMap<String, String>;

const DISC: &str = "    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 20 mm)\n    }\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n";
const BODY: &str = include_str!("../../../../docs/simulation/examples/geometry/cantilever.step");

fn compile(path: &str, files: &Files) -> Value {
    runmat_geometry_wasm_host::cad::install_occt();
    let args = [path, &files[path], &json!(files).to_string(), "{}"];
    let request = json!({ "fn": "compile", "args": args }).to_string();
    serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&request)).expect("json")
}

fn names(list: &Value) -> Vec<String> {
    let list = list.as_array().unwrap_or_else(|| panic!("a list: {list}"));
    list.iter()
        .map(|f| f.as_str().unwrap().to_owned())
        .collect()
}

/// The answer for `path` without its `reads`, which it gives beside: checked against a project
/// that has nothing but the design and the files listed.
fn built(path: &str, files: &Files) -> (Value, Value) {
    let mut out = compile(path, files);
    let reads = out.as_object_mut().unwrap().remove("reads").expect("reads");
    let listed = names(&reads["files"]);
    assert!(
        listed.is_sorted() && !listed.iter().any(|f| f == path),
        "{listed:?}"
    );
    assert!(names(&reads["missing"])
        .iter()
        .all(|f| !files.contains_key(f)));
    let only = |keep: &[String]| -> Files {
        let kept = |p: &str| p == path || keep.iter().any(|k| k == p);
        let held = files.iter().filter(|(p, _)| kept(p));
        held.map(|(p, t)| (p.clone(), t.clone())).collect()
    };
    let mut alone = compile(path, &only(&listed));
    assert_eq!(
        alone.as_object_mut().unwrap().remove("reads"),
        Some(reads.clone()),
        "{path}"
    );
    assert!(alone == out, "{path}: the listed files give another answer");
    (out, reads)
}

/// `byFile` of an assembly's `reads` with the names in place of their positions.
fn by_file(reads: &Value) -> BTreeMap<String, [Vec<String>; 2]> {
    let lists = ["files", "missing"].map(|k| (k, names(&reads[k])));
    reads["byFile"]
        .as_object()
        .expect("byFile")
        .iter()
        .map(|(file, at)| {
            let of = |(key, list): &(&str, Vec<String>)| {
                let at = at[*key].as_array().unwrap();
                at.iter()
                    .map(|i| list[i.as_u64().unwrap() as usize].clone())
                    .collect()
            };
            (file.clone(), [of(&lists[0]), of(&lists[1])])
        })
        .collect()
}

fn project() -> Files {
    let part = |name: &str, more: &str| format!("part {name} {{\n{DISC}{more}}}\n");
    [
        ("/p/plain.part", part("plain", "")),
        ("/p/pinned.part", part("pinned", "    feature pin = library(def = \"library/pin.part\")\n")),
        ("/p/lost.part", part("lost", "    feature pin = library(def = \"library/gone.part\")\n")),
        ("/p/vendor.part", "part vendor {\n    feature step = import(source = \"vendor/body.step\", digest = \"unrecorded\")\n}\n".to_owned()),
        ("/p/looks.part", format!("import {{ steel }} from \"./materials.module\"\n\npart looks {{\n{DISC}    output looks = {{ body = feature.disc.body, material = steel }}\n}}\n")),
        ("/p/library/pin.part", "part pin {\n    sketch s on origin.xy {\n        c = circle(center = [50 mm, 30 mm], radius = 6 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 20 mm)\n}\n".to_owned()),
        ("/p/vendor/body.step", BODY.to_owned()),
        ("/p/materials.module", "material steel = {\n    mass_density = 7850 kg/m^3\n}\n".to_owned()),
        ("/p/unit.assembly", "import { looks, plain } from \".\"\n\nassembly unit {\n    instance a : looks\n    instance b : plain\n}\n".to_owned()),
        ("/p/rig.assembly", "import { lost, pinned, unit, vendor } from \".\"\n\nassembly rig {\n    instance u : unit\n    instance p : pinned\n    instance l : lost\n    instance v : vendor\n}\n".to_owned()),
        ("/p/views.drawing", "import { pinned } from \"./pinned.part\"\n\ndrawing views {\n    format a3 = {\n        size = iso(name = A3)\n        title_block = []\n    }\n\n    sheet s1 {\n        format = a3\n        scale = 1/1\n        projection = third_angle\n\n        view front = standard(orientation = front, model = pinned, at = [120, 120] mm, display = visible_lines)\n    }\n}\n".to_owned()),
        ("/p/notes.txt", "not a design".to_owned()),
    ]
    .into_iter()
    .map(|(p, t)| (p.to_owned(), t))
    .collect()
}

fn list(files: &[&str]) -> Vec<String> {
    files.iter().map(|f| format!("/p/{f}")).collect()
}

#[test]
fn a_build_lists_the_files_it_used_and_the_ones_it_looked_for() {
    let files = project();
    for (path, used, missing) in [
        // A part's answer also lists what the project's library offers.
        ("/p/plain.part", &["library/pin.part"][..], &[][..]),
        (
            "/p/looks.part",
            &["library/pin.part", "materials.module"],
            &[],
        ),
        (
            "/p/vendor.part",
            &["library/pin.part", "vendor/body.step"],
            &[],
        ),
        (
            "/p/lost.part",
            &["library/pin.part"],
            &["library/gone.part"],
        ),
        (
            "/p/views.drawing",
            &["library/pin.part", "pinned.part"],
            &[],
        ),
        (
            "/p/unit.assembly",
            &["looks.part", "materials.module", "plain.part"],
            &[],
        ),
        (
            "/p/rig.assembly",
            &[
                "library/pin.part",
                "looks.part",
                "lost.part",
                "materials.module",
                "pinned.part",
                "plain.part",
                "unit.assembly",
                "vendor.part",
                "vendor/body.step",
            ],
            &["library/gone.part"],
        ),
    ] {
        let (_, reads) = built(path, &files);
        assert_eq!(names(&reads["files"]), list(used), "{path}");
        assert_eq!(names(&reads["missing"]), list(missing), "{path}");
        assert_eq!(
            reads.get("byFile").is_some(),
            path.ends_with(".assembly"),
            "{path}"
        );
    }
}

#[test]
fn an_assembly_says_what_each_design_in_it_needs() {
    let (_, reads) = built("/p/rig.assembly", &project());
    let want = [
        ("looks.part", &["materials.module"][..], &[][..]),
        ("lost.part", &[], &["library/gone.part"]),
        ("pinned.part", &["library/pin.part"], &[]),
        ("plain.part", &[], &[]),
        (
            "unit.assembly",
            &["looks.part", "materials.module", "plain.part"],
            &[],
        ),
        ("vendor.part", &["vendor/body.step"], &[]),
    ];
    let want =
        want.map(|(file, used, missing)| (format!("/p/{file}"), [list(used), list(missing)]));
    assert_eq!(by_file(&reads), want.into());
}

/// A function can read any file, so a design that calls one has no list, and neither has an
/// assembly it is in. The parts beside it keep theirs in an assembly that has one.
#[test]
fn a_design_that_calls_a_function_has_no_list() {
    let mut files = project();
    files.insert(
        "/p/calls.part".into(),
        format!(
            "part calls {{\n    let h : length = tall(2 mm)\n{}}}\n",
            DISC.replace("5 mm", "let.h")
        ),
    );
    files.insert(
        "/p/tall.m".into(),
        "function y = tall(x)\n  y = 2 * x;\nend\n".into(),
    );
    files.insert("/p/both.assembly".into(), "import { calls, plain } from \".\"\n\nassembly both {\n    instance a : calls\n    instance b : plain\n}\n".into());
    assert!(compile("/p/calls.part", &files).get("reads").is_none());
    assert!(compile("/p/both.assembly", &files).get("reads").is_none());
    assert!(compile("/p/plain.part", &files).get("reads").is_some());
}

/// A real product with circuit boards: the listed files build it, and each design in it alone.
#[test]
fn the_drone_builds_from_the_files_it_lists() {
    fn read(dir: &Path, at: &str, out: &mut Files) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap().path();
            let path = format!("{at}/{}", entry.file_name().unwrap().to_str().unwrap());
            if entry.is_dir() {
                read(&entry, &path, out);
            } else if let Ok(text) = std::fs::read_to_string(&entry) {
                out.insert(path, text);
            }
        }
    }
    let mut files = Files::new();
    let drone = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runmat-cad/wasm/tests/drone");
    read(&drone, "/drone", &mut files);
    let (_, reads) = built("/drone/drone.assembly", &files);
    let each = by_file(&reads);
    assert!(
        each.keys().any(|f| f.ends_with(".circuit")),
        "{:?}",
        each.keys()
    );
    let listed = names(&reads["files"]);
    assert!(
        listed.len() < files.len() - 1,
        "the drawings aren't the assembly's"
    );
    let shape = |out: Value| out["display"].clone();
    for (path, [used, _]) in each.iter().filter(|(p, _)| !p.ends_with(".circuit")) {
        let held = files.iter().filter(|(p, _)| *p == path || used.contains(p));
        let only: Files = held.map(|(p, t)| (p.clone(), t.clone())).collect();
        let (whole, alone) = (shape(compile(path, &files)), shape(compile(path, &only)));
        assert!(
            whole["data"].is_object() && whole == alone,
            "{path}: its files give another shape"
        );
    }
}
