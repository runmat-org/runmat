//! A study's geometry from a part whose dimensions `.m` functions compute.
#![cfg(all(feature = "m-values", feature = "occt"))]

use runmat_design_tools::inspect::m_values::install_for_studies;
use runmat_runtime::geometry::design_source::read_design_geometry;
use std::path::Path;

fn part(radius: &str) -> String {
    format!(
        "part beam {{
    input w : length = 40 mm
    let t = {radius}
    sketch s on origin.xy {{ c = circle(center=[0 mm,0 mm], radius=t) }}
    feature b = extrude(profile=sketch.s, distance=input.w)
    output p = {{ body = feature.b.body }}
}}
"
    )
}

/// `sizer(w = input.w)` computes the radius.
const COMPUTED: &str = "sizer(w = input.w) as m";
/// The same function when it uses more than its arguments.
const VOLATILE: &str = "volatile sizer(w = input.w) as m";

fn write(folder: &Path, name: &str, text: &str) {
    std::fs::write(folder.join(name), text).unwrap();
}

/// The header, which names the digest of the design's files, and the geometry.
fn geometry(folder: &Path, name: &str) -> Result<(String, String), String> {
    let bytes = read_design_geometry(&folder.join(name))?;
    let text = String::from_utf8(bytes).unwrap();
    let (header, data) = text.split_once("ENDSEC;").unwrap();
    Ok((header.to_owned(), data.to_owned()))
}

fn project() -> (tempfile::TempDir, std::path::PathBuf) {
    install_for_studies();
    let place = tempfile::tempdir().unwrap();
    let folder = place.path().canonicalize().unwrap();
    write(&folder, "runmat.toml", "");
    write(&folder, "beam.part", &part(COMPUTED));
    (place, folder)
}

#[test]
fn a_study_has_the_dimensions_the_function_computes() {
    let (_place, folder) = project();
    let (_plain, literal) = project();
    write(&literal, "beam.part", &part("20 mm"));
    let twenty = geometry(&literal, "beam.part").unwrap();
    write(&literal, "beam.part", &part("10 mm"));
    let ten = geometry(&literal, "beam.part").unwrap();
    assert_ne!(twenty.1, ten.1);

    write(
        &folder,
        "sizer.m",
        "function r = sizer(w)\nr = w / 2;\nend\n",
    );
    let first = geometry(&folder, "beam.part").unwrap();
    assert_eq!(first.1, twenty.1);
    assert_eq!(geometry(&folder, "beam.part").unwrap(), first);

    // Only the function changes: the study has the new shape, and another identity.
    write(
        &folder,
        "sizer.m",
        "function r = sizer(w)\nr = w / 4;\nend\n",
    );
    let second = geometry(&folder, "beam.part").unwrap();
    assert_eq!(second.1, ten.1);
    assert_ne!(second.0, first.0);
}

#[test]
fn a_study_follows_the_data_its_function_reads() {
    let (_place, folder) = project();
    let sizer = format!(
        "function r = sizer(w)\nr = w / readmatrix('{}');\nend\n",
        folder.join("ratio.csv").display()
    );
    write(&folder, "sizer.m", &sizer);
    write(&folder, "beam.part", &part(VOLATILE));
    write(&folder, "ratio.csv", "2\n");
    let first = geometry(&folder, "beam.part").unwrap();
    write(&folder, "ratio.csv", "4\n");
    assert_ne!(geometry(&folder, "beam.part").unwrap().1, first.1);
    write(&folder, "ratio.csv", "2\n");
    assert_eq!(geometry(&folder, "beam.part").unwrap(), first);
}

#[test]
fn an_assembly_places_a_configuration_with_its_computed_dimensions() {
    let assembly = "import { beam } from \"./beam.part\"

assembly rig {
    instance a : beam = { inputs = { w = 80 mm } }
}
";
    let (_place, folder) = project();
    write(
        &folder,
        "sizer.m",
        "function r = sizer(w)\nr = w / 4;\nend\n",
    );
    write(&folder, "rig.assembly", assembly);
    let computed = geometry(&folder, "rig.assembly").unwrap();
    let (_plain, literal) = project();
    write(&literal, "beam.part", &part("20 mm"));
    write(&literal, "rig.assembly", assembly);
    assert_eq!(computed.1, geometry(&literal, "rig.assembly").unwrap().1);
}

#[test]
fn a_function_that_runs_a_program_is_refused_in_a_study() {
    let (_place, folder) = project();
    write(&folder, "beam.part", &part(VOLATILE));
    write(
        &folder,
        "sizer.m",
        "function r = sizer(w)\nsystem('echo 1');\nr = w / 2;\nend\n",
    );
    let error = geometry(&folder, "beam.part").unwrap_err();
    assert!(error.contains("'system' runs another program"), "{error}");
}
