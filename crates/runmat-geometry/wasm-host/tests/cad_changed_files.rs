//! A host that stays open draws an assembly from the files as they are now. After a STEP file, a
//! library file or a gauge table that a part reads changes, the assembly has the new part: placed
//! as it is, in a configuration of its own, cut by an assembly feature, or pinned to a released
//! revision. A page that holds the old display is sent the new one.
//!
//! Each case compares the open host with a thread that has built nothing.

use serde_json::{json, Value};
use std::collections::BTreeMap;

type Files = BTreeMap<String, String>;

const BRACKET: &str = include_str!("../../../../docs/simulation/examples/geometry/bracket.step");
const BEAM: &str = include_str!("../../../../docs/simulation/examples/geometry/cantilever.step");

const IMPORTED: &str = "part block {\n    input grow : length = 1 mm\n    feature step = import(source = \"vendor/body.step\", digest = \"unrecorded\")\n}\n";
const WITH_PIN: &str = "part block {\n    input grow : length = 1 mm\n    sketch s on origin.xy {\n        c = circle(center = [0 mm, 0 mm], radius = 20 mm)\n    }\n    feature disc = extrude(profile = sketch.s, distance = 5 mm)\n    feature pin = library(def = \"library/pin.part\")\n}\n";
const PIN: &str = "part pin {\n    sketch s on origin.xy {\n        c = circle(center = [50 mm, 30 mm], radius = 6 mm)\n    }\n    feature body = extrude(profile = sketch.s, distance = 20 mm)\n}\n";
const SHEET: &str = "part block {\n    input grow : length = 1 mm\n    sketch s1 on origin.zx {\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = { thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) },\n    )\n}\n";
const TABLE: &str = "gauge,thickness_mm,bend_radius_mm,k_factor\nA,3,4,0.4\n";

const PLACED: &str =
    "import { block } from \"./block.part\"\n\nassembly rig {\n    instance one : block\n}\n";
const CONFIGURED: &str = "import { block } from \"./block.part\"\n\nassembly rig {\n    instance one : block = { inputs = { grow = 2 mm } }\n}\n";
const CUT: &str = "import { block } from \"./block.part\"\n\nassembly rig {\n    instance one : block\n    sketch hole on origin.xy {\n        c = circle(center = [10 mm, 10 mm], radius = 3 mm)\n    }\n    operation slot = cut(profile = sketch.hole, extent = through_all, both = true, components = [one])\n}\n";

fn call(function: &str, args: &[&str]) -> Value {
    let request = json!({ "fn": function, "args": args }).to_string();
    serde_json::from_str(&runmat_geometry_wasm_host::cad::call(&request)).expect("json")
}

fn files(list: &[(&str, &str)]) -> Files {
    list.iter()
        .map(|(p, t)| ((*p).to_owned(), (*t).to_owned()))
        .collect()
}

/// The rig's prototypes over `files`, for a page that holds the displays `known`.
fn prototypes(files: &Files, known: &[Value]) -> Vec<Value> {
    let path = "/p/rig.assembly";
    let out = call(
        "compile",
        &[
            path,
            &files[path],
            &json!(files).to_string(),
            &json!({ "known": known }).to_string(),
        ],
    );
    let errors: Vec<&Value> = out["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["severity"] == "error")
        .collect();
    assert!(errors.is_empty(), "{errors:?}");
    let list = out["display"]["data"]["prototypes"]
        .as_array()
        .unwrap_or_else(|| panic!("the rig draws: {out}"))
        .clone();
    assert!(!list.is_empty());
    list
}

fn digests(list: &[Value]) -> Vec<Value> {
    list.iter().map(|p| p["digest"].clone()).collect()
}

/// [`prototypes`] on a thread that has built nothing.
fn fresh(files: &Files) -> Vec<Value> {
    std::thread::scope(|s| s.spawn(|| prototypes(files, &[])).join().unwrap())
}

/// Builds the rig over `before` and then `after` in one host.
fn shows_the_change(what: &str, before: &Files, after: &Files) {
    let parts = |list: &[Value]| -> Vec<Value> { list.iter().map(|p| p["part"].clone()).collect() };
    let (old, new) = (fresh(before), fresh(after));
    assert!(parts(&old) != parts(&new), "{what}: the change shows");
    std::thread::scope(|s| {
        s.spawn(|| {
            let first = prototypes(before, &[]);
            assert!(parts(&first) == parts(&old), "{what}: the first build");
            let again = prototypes(before, &digests(&first));
            assert!(
                again.iter().all(|p| p["reused"] == true),
                "{what}: an unchanged part is not sent again"
            );
            let drawn = prototypes(after, &[]);
            assert!(
                parts(&drawn) == parts(&new),
                "{what}: the old part is drawn"
            );
            let page = prototypes(after, &digests(&first));
            assert!(
                page.iter().all(|p| p.get("reused").is_none()),
                "{what}: a page that holds the old part is told to keep it"
            );
            assert!(
                parts(&page) == parts(&new),
                "{what}: the page is sent the new part"
            );
            let back = prototypes(before, &[]);
            assert!(parts(&back) == parts(&old), "{what}: the change undone");
        })
        .join()
        .unwrap();
    });
}

fn step(rig: &str) -> [Files; 2] {
    [BRACKET, BEAM].map(|text| {
        files(&[
            ("/p/block.part", IMPORTED),
            ("/p/rig.assembly", rig),
            ("/p/vendor/body.step", text),
        ])
    })
}

fn library(rig: &str) -> [Files; 2] {
    ["20 mm", "31 mm"].map(|height| {
        files(&[
            ("/p/block.part", WITH_PIN),
            ("/p/rig.assembly", rig),
            ("/p/library/pin.part", &PIN.replace("20 mm", height)),
        ])
    })
}

fn table(rig: &str) -> [Files; 2] {
    let held = files(&[("/p/tables/g.csv", TABLE)]);
    let request = json!({
        "command": "sheet-metal.gauge",
        "values": { "gauges": "file", "file": "tables/g.csv", "gauge": "A" },
    });
    let out = call(
        "edit",
        &[
            "/p/block.part",
            SHEET,
            &json!(held).to_string(),
            &request.to_string(),
        ],
    );
    let sheet = out["files"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("the gauge is set: {out}"))
        .to_owned();
    ["A,3,4,0.4", "A,5,6,0.4"].map(|row| {
        files(&[
            ("/p/block.part", &sheet),
            ("/p/rig.assembly", rig),
            ("/p/tables/g.csv", &TABLE.replace("A,3,4,0.4", row)),
        ])
    })
}

macro_rules! changed_file {
    ($($name:ident: $files:ident in $rig:expr;)*) => {$(
        #[test]
        fn $name() {
            let [before, after] = $files($rig);
            shows_the_change(stringify!($name), &before, &after);
        }
    )*};
}

changed_file! {
    step_file_of_a_placed_part: step in PLACED;
    step_file_of_a_configured_part: step in CONFIGURED;
    step_file_of_a_cut_part: step in CUT;
    library_file_of_a_placed_part: library in PLACED;
    library_file_of_a_configured_part: library in CONFIGURED;
    library_file_of_a_cut_part: library in CUT;
    table_of_a_placed_part: table in PLACED;
    table_of_a_configured_part: table in CONFIGURED;
    table_of_a_cut_part: table in CUT;
}

/// A released revision keeps its text and reads the project's STEP file as it is now.
fn pinned(rig: &str) -> [Files; 2] {
    use runmat_cad::refs::release_store::{store_path, Release, ReleaseStore};
    let mut store = ReleaseStore::new("/p/block.part");
    store.releases.push(Release {
        revision: runmat_cad::ids::RevisionId::new("R1"),
        text: IMPORTED.to_owned(),
    });
    step(&rig.replace("\"./block.part\"", "\"./block.part\" @ \"R1\"")).map(|mut files| {
        files.insert(store_path("/p/block.part"), store.to_text());
        files
    })
}

changed_file! {
    step_file_of_a_released_revision: pinned in PLACED;
    step_file_of_a_configured_released_revision: pinned in CONFIGURED;
}

/// An import finds its file by the end of its path, so a file in another folder can be the one it
/// reads.
#[test]
fn step_file_found_in_another_folder() {
    let [before, after] = step(CONFIGURED).map(|mut files| {
        let text = files.remove("/p/vendor/body.step").unwrap();
        files.insert("/p/shared/vendor/body.step".to_owned(), text);
        files
    });
    shows_the_change("another folder", &before, &after);
}

/// A part drawn as one of its representations, after an edit that leaves its text as long as it
/// was.
#[test]
fn a_represented_part_shows_an_edit_of_the_same_length() {
    let bar = |length: &str| {
        files(&[
            (
                "/p/block.part",
                &format!("part block {{\n    sketch s1 on origin.xy {{\n        l1 = line(start = [0 mm, 0 mm], end = [20 mm, 0 mm])\n        l2 = line(start = [20 mm, 0 mm], end = [20 mm, 10 mm])\n        l3 = line(start = [20 mm, 10 mm], end = [0 mm, 10 mm])\n        l4 = line(start = [0 mm, 10 mm], end = [0 mm, 0 mm])\n    }}\n    feature body = extrude(profile = sketch.s1, distance = {length})\n    representation spar : beam = {{}}\n}}\n"),
            ),
            (
                "/p/rig.assembly",
                "import { block } from \"./block.part\"\n\nassembly rig {\n    instance one : block = { representation = beam }\n}\n",
            ),
        ])
    };
    shows_the_change("a represented part", &bar("300 mm"), &bar("340 mm"));
}
