//! An assembly as a study's geometry, on OCCT: the study stops when a part it would hold reports
//! an error, names a gauge or bend table that can't be read, or can't be read itself. It names each
//! one. A part the study leaves out stops nothing. The assembly's STEP export writes what it can,
//! with a note, and stops for a table that can't be read.

use runmat_cad_wasm::exchange::study::study_geometry;
use runmat_cad_wasm::exchange::{assembly_step, AssemblyStep};
use runmat_cad_wasm::runtime::Files;

const RIG: &str = "/p/rig.assembly";

fn plate(name: &str, profile: &str) -> String {
    format!(
        "part {name} {{\n    sketch s on origin.xy {{\n        c = circle(center = [0 mm, 0 mm], radius = 10 mm)\n    }}\n    feature body = extrude(profile = sketch.{profile}, distance = 5 mm)\n}}\n"
    )
}

/// An assembly of `instances` (`name : design`, with their fields), each design imported from the
/// file of its name.
fn assembly(name: &str, uses: &[&str], instances: &[&str]) -> String {
    let imports: String = uses
        .iter()
        .map(|file| {
            format!(
                "import {{ {} }} from \"./{file}\"\n",
                file.split('.').next().unwrap()
            )
        })
        .collect();
    let instances: String = instances
        .iter()
        .map(|line| format!("    instance {line}\n"))
        .collect();
    format!("{imports}\nassembly {name} {{\n{instances}}}\n")
}

fn files(texts: &[(&str, String)]) -> Files {
    runmat_geometry_wasm_host::cad::install_occt();
    texts
        .iter()
        .map(|(name, text)| (format!("/p/{name}"), text.clone()))
        .collect()
}

fn study(files: &Files) -> Result<String, String> {
    study_geometry(RIG, files, None).map(|bytes| String::from_utf8(bytes).expect("STEP text"))
}

fn export(files: &Files) -> AssemblyStep {
    assembly_step(RIG, &files[RIG], files)
        .expect("the export writes the rest")
        .expect("OCCT writes STEP")
}

/// The solids in a STEP file.
fn solids(step: &str) -> usize {
    step.matches("MANIFOLD_SOLID_BREP(").count()
}

const BAD: &str = "`bad.part` doesn't regenerate (line 5): ";

#[test]
fn a_part_with_an_error_stops_the_study_and_not_the_export() {
    let files = files(&[
        ("good.part", plate("good", "s")),
        ("bad.part", plate("bad", "missing")),
        (
            "rig.assembly",
            assembly(
                "rig",
                &["good.part", "bad.part"],
                &["one : good", "two : bad"],
            ),
        ),
    ]);
    let error = study(&files).expect_err("the study stops");
    assert!(error.starts_with(&format!("`two`: {BAD}")), "{error}");
    assert!(error.contains("missing"), "{error}");
    assert!(!error.contains("good"), "{error}");
    let exported = export(&files);
    assert_eq!(solids(&String::from_utf8(exported.step).unwrap()), 1);
}

#[test]
fn a_part_that_cant_be_read_stops_the_study() {
    let mut files = files(&[
        ("good.part", plate("good", "s")),
        ("gone.part", plate("gone", "s")),
        (
            "rig.assembly",
            assembly(
                "rig",
                &["good.part", "gone.part"],
                &["one : good", "two : gone"],
            ),
        ),
    ]);
    assert_eq!(solids(&study(&files).expect("both parts are here")), 2);
    // Its text doesn't parse: the export writes the rest and says so.
    files.insert("/p/gone.part".into(), "part gone {\n    feature\n".into());
    let error = study(&files).expect_err("the study stops");
    assert!(error.starts_with("`two`: "), "{error}");
    assert!(error.contains("gone.part"), "{error}");
    let exported = export(&files);
    assert_eq!(solids(&String::from_utf8(exported.step).unwrap()), 1);
    assert!(
        exported
            .notes
            .iter()
            .any(|n| n.contains("two isn't written")),
        "{:?}",
        exported.notes
    );
    // Its file is gone: the assembly itself doesn't compile without its import.
    files.remove("/p/gone.part");
    let error = study(&files).expect_err("the study stops");
    assert!(error.contains("gone.part"), "{error}");
}

#[test]
fn a_sub_assembly_stops_the_study_for_what_is_in_it() {
    let nested = |inner: Option<String>, part: &str| {
        let mut all = files(&[
            ("good.part", plate("good", "s")),
            ("bad.part", plate("bad", "missing")),
            (
                "rig.assembly",
                assembly(
                    "rig",
                    &["good.part", "inner.assembly"],
                    &["one : good", "two : inner"],
                ),
            ),
        ]);
        let inner = inner.unwrap_or_else(|| {
            assembly(
                "inner",
                &[&format!("{part}.part")],
                &[&format!("a : {part}")],
            )
        });
        all.insert("/p/inner.assembly".into(), inner);
        all
    };
    study(&nested(None, "good")).expect("all is well");
    let error = study(&nested(None, "bad")).expect_err("a nested part has an error");
    assert!(error.starts_with(&format!("`two/a`: {BAD}")), "{error}");
    let error = study(&nested(None, "gone")).expect_err("a nested part is missing");
    assert!(
        error.starts_with("`two`: `inner.assembly` can't be read: "),
        "{error}"
    );
    assert!(error.contains("gone.part"), "{error}");
    let broken = "assembly inner {\n    instance a good\n".to_owned();
    let error = study(&nested(Some(broken), "good")).expect_err("the sub-assembly doesn't parse");
    assert!(error.starts_with("`two`: "), "{error}");
    assert!(error.contains("inner.assembly"), "{error}");
    let mut gone = nested(None, "good");
    gone.remove("/p/inner.assembly");
    let error = study(&gone).expect_err("the sub-assembly is missing");
    assert!(error.contains("inner.assembly"), "{error}");
}

#[test]
fn a_part_the_study_leaves_out_stops_nothing() {
    // Suppressed: the assembly doesn't hold it.
    let suppressed = files(&[
        ("good.part", plate("good", "s")),
        ("bad.part", plate("bad", "missing")),
        (
            "rig.assembly",
            assembly(
                "rig",
                &["good.part", "bad.part"],
                &["one : good", "two : bad = { suppressed = true }"],
            ),
        ),
    ]);
    assert_eq!(solids(&study(&suppressed).expect("a suppressed part")), 1);
    // Under an `interface` representation, which stands in for what is in the sub-assembly.
    let represented = |representation: &str| {
        files(&[
            ("good.part", plate("good", "s")),
            ("bad.part", plate("bad", "missing")),
            (
                "inner.assembly",
                assembly("inner", &["bad.part"], &["a : bad"]),
            ),
            (
                "rig.assembly",
                assembly(
                    "rig",
                    &["good.part", "inner.assembly"],
                    &[
                        "one : good",
                        &format!("two : inner = {{ representation = {representation} }}"),
                    ],
                ),
            ),
        ])
    };
    let step = study(&represented("interface")).expect("an interface representation");
    assert_eq!(solids(&step), 1);
    // An envelope stands in only on screen: the study would hold the part.
    let error = study(&represented("envelope")).expect_err("the part is in the study");
    assert!(error.starts_with(&format!("`two/a`: {BAD}")), "{error}");
}

#[test]
fn several_parts_are_named_once_each_and_the_rest_counted() {
    let names: Vec<String> = (1..=7).map(|i| format!("bad{i}")).collect();
    let mut all = files(&[("good.part", plate("good", "s"))]);
    for name in &names {
        all.insert(format!("/p/{name}.part"), plate(name, "missing"));
    }
    let uses: Vec<String> = names.iter().map(|n| format!("{n}.part")).collect();
    let uses: Vec<&str> = uses.iter().map(String::as_str).collect();
    let mut instances: Vec<String> = names.iter().map(|n| format!("{n}_a : {n}")).collect();
    instances.push("bad1_b : bad1".into());
    instances.extend(["bad2_b : bad2".into(), "bad2_c : bad2".into()]);
    let instances: Vec<&str> = instances.iter().map(String::as_str).collect();
    all.insert(RIG.into(), assembly("rig", &uses, &instances));
    let error = study(&all).expect_err("the study stops");
    assert!(
        error.starts_with("`bad1_a` and `bad1_b`: `bad1.part` doesn't regenerate"),
        "{error}"
    );
    assert!(
        error.contains("; `bad2_a` and 2 more: `bad2.part` "),
        "{error}"
    );
    assert_eq!(error.matches("doesn't regenerate").count(), 5, "{error}");
    assert!(error.ends_with("; 2 more parts have errors"), "{error}");
}

const TABLE: &str = "gauge,thickness_mm,bend_radius_mm,k_factor\nA,3,4,0.4\n";
const BENDS: &str = "thickness_mm,radius_mm,angle_deg,allowance_mm\n2,2,90,3.6\n";

/// A bent sheet with `settings` as its table line, placed beside a plate.
fn with_sheet(settings: &str) -> Files {
    let sheet = format!(
        "part sheet {{\n{settings}    sketch s1 on origin.zx {{\n        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])\n        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])\n    }}\n    feature base = sheet_metal.base_flange(\n        profile = sketch.s1,\n        depth = 40 mm,\n        rules = {{ thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) }},\n    )\n}}\n"
    );
    files(&[
        ("good.part", plate("good", "s")),
        ("sheet.part", sheet),
        ("tables/shop.csv", TABLE.to_owned()),
        ("tables/bends.csv", BENDS.to_owned()),
        (
            "rig.assembly",
            assembly(
                "rig",
                &["good.part", "sheet.part"],
                &["one : good", "two : sheet"],
            ),
        ),
    ])
}

#[test]
fn a_table_that_cant_be_read_stops_the_study_and_the_export() {
    let part = |files: &Files| study_geometry("/p/sheet.part", files, None);
    let cases = [
        (
            "gauges = \"tables/shop.csv\", gauge = \"A\"",
            "tables/shop.csv",
        ),
        ("bend_table = \"tables/bends.csv\"", "tables/bends.csv"),
    ];
    for (settings, table) in cases {
        let mut files = with_sheet(&format!("    sheet_metal = {{ {settings} }}\n"));
        part(&files).unwrap_or_else(|e| panic!("{table}: {e}"));
        assert_eq!(solids(&study(&files).expect("the table is here")), 2);
        files.insert(format!("/p/{table}"), "not a table\n".into());
        let broken = files.clone();
        files.remove(&format!("/p/{table}"));
        for files in [&broken, &files] {
            let error = part(files).expect_err("the study stops");
            assert!(error.starts_with("`sheet.part`: "), "{error}");
            assert!(error.contains(table), "{error}");
            let error = study(files).expect_err("the study stops");
            assert!(error.starts_with("`two`: `sheet.part`: "), "{error}");
            assert!(error.contains(table), "{error}");
            let error = assembly_step(RIG, &files[RIG], files).expect_err("the export stops");
            assert!(error.starts_with("sheet.part"), "{error}");
            assert!(error.contains(table), "{error}");
            assert!(error.ends_with("Nothing was exported."), "{error}");
        }
    }
}

#[test]
fn a_gauge_the_table_lacks_stops_the_study() {
    let files = with_sheet("    sheet_metal = { gauges = \"tables/shop.csv\", gauge = \"B\" }\n");
    for error in [
        study_geometry("/p/sheet.part", &files, None).expect_err("the part"),
        study(&files).expect_err("the assembly"),
    ] {
        assert!(error.contains("`sheet.part`"), "{error}");
        assert!(
            error.contains("`tables/shop.csv` has no gauge `B`"),
            "{error}"
        );
    }
}

#[test]
fn a_built_in_table_or_none_stops_nothing() {
    for settings in [
        "",
        "    sheet_metal = { gauges = steel, gauge = \"16\" }\n",
        "    sheet_metal = { bend_table = din6935 }\n",
    ] {
        let files = with_sheet(settings);
        study_geometry("/p/sheet.part", &files, None).unwrap_or_else(|e| panic!("{settings}{e}"));
        assert_eq!(solids(&study(&files).expect("no table is missing")), 2);
    }
}
