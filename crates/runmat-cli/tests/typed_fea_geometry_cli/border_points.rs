//! A stress output on the border of two bonded parts tells which part it was read from. The
//! blocks are stretched together along the border, so the stiffer steel carries more stress.
use super::*;

const SOURCE: &str = r#"import { copper, steel } from "./materials.module"
geometry stack {
    file = "./geometry/stacked-blocks.step"
    units = mm
    interfaces = shared
    region copper : solid { select name "Copper"; expect exactly_one }
    region steel : solid { select name "Steel"; expect exactly_one }
    region x0 : face { select name "Side x0"; expect one_or_more }
    region x1 : face { select name "Side x1"; expect one_or_more }
    region bottom : face { select name "Cold face"; expect exactly_one }
}
mesh stack on geometry.stack {
    tetrahedra {
        order = linear
        target_size = 5 mm
        maximum_deviation = 0.1 mm
    }
}
model stack {
    assign material.copper to geometry.stack.region.copper
    assign material.steel to geometry.stack.region.steel
    constraint bottom { structural.prescribed { target = geometry.stack.region.bottom; frame = global; uy = 0 m; uz = 0 m } }
    constraint x0 { structural.prescribed { target = geometry.stack.region.x0; frame = global; ux = 0 m } }
    constraint x1 { structural.prescribed { target = geometry.stack.region.x1; frame = global; ux = 0.02 mm } }
}
study stack {
    geometry = geometry.stack
    mesh = mesh.stack
    model = model.stack
    analysis static { structural static {} }
    output border = interpolate(von_mises(analysis.static.field.element.stress), at = [10 mm, 10 mm, 10 mm])
    output steel_side = interpolate(von_mises(analysis.static.field.element.stress), at = [10 mm, 10 mm, 9.9 mm])
    assessment limit { value = output.steel_side; maximum = 900 GPa; evidence = authored_samples }
}
"#;
const MATERIALS: &str = "material copper = { mass_density = 8960 kg/m^3
    elastic = { youngs_modulus = 110 GPa, poisson_ratio = 0.34 } }
material steel = { mass_density = 7850 kg/m^3
    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 } }
";

fn project() -> TempDir {
    let project = TempDir::new().unwrap();
    fs::create_dir_all(project.path().join("geometry")).unwrap();
    // The example's blocks, with the faces at both ends along x named.
    let mut geometry =
        include_str!("../../../../docs/simulation/examples/geometry/stacked-blocks.step")
            .to_owned();
    for (entity, name) in [
        ("#39", "Side x0"),
        ("#388", "Side x0"),
        ("#159", "Side x1"),
        ("#508", "Side x1"),
    ] {
        let unnamed = format!("{entity} = ADVANCED_FACE(''");
        assert_eq!(geometry.matches(&unnamed).count(), 1, "{entity}");
        geometry = geometry.replace(&unnamed, &format!("{entity} = ADVANCED_FACE('{name}'"));
    }
    fs::write(
        project.path().join("geometry/stacked-blocks.step"),
        geometry,
    )
    .unwrap();
    fs::write(project.path().join("materials.module"), MATERIALS).unwrap();
    fs::write(project.path().join("study.fea"), SOURCE).unwrap();
    project
}

fn output(project: &TempDir, args: &[&str]) -> String {
    let output = runmat(project, args);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
}

/// The two sentences the study can give, by the part read.
fn sentences() -> [String; 2] {
    [("steel", "copper"), ("copper", "steel")].map(|(read, other)| {
        format!(
            "Output `border` is on the border between parts. Its value comes from `{read}`; \
             `{other}` has another value there. For the value of one part, use a point just \
             inside it."
        )
    })
}

#[test]
fn a_static_study_warns_for_the_output_on_the_border_only() {
    let project = project();
    let run: Value =
        serde_json::from_str(&output(&project, &["run", "study.fea", "--json"])).unwrap();
    let diagnostics = run["diagnostics"].as_array().unwrap();
    assert_eq!(diagnostics.len(), 1, "{diagnostics:#?}");
    assert_eq!(diagnostics[0]["code"], "FEA_POINT_ON_PART_BORDER");
    let message = diagnostics[0]["message"].as_str().unwrap();
    assert!(
        sentences().iter().any(|known| known == message),
        "{message}"
    );
    assert_eq!(run["assessments"][0]["result"]["status"], "passed");

    let text = output(&project, &["run", "study.fea"]);
    assert_eq!(text.matches(message).count(), 1, "{text}");
}

/// A stretch of 20 % is too large for a linear study, so the run also has a movement warning.
#[test]
fn reassess_repeats_each_warning_of_the_saved_run_once() {
    let project = project();
    let source = SOURCE.replace("ux = 0.02 mm", "ux = 4 mm");
    fs::write(project.path().join("study.fea"), &source).unwrap();
    let run: Value =
        serde_json::from_str(&output(&project, &["run", "study.fea", "--json"])).unwrap();
    let message = |code: &str| {
        run["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|diagnostic| diagnostic["code"] == code)
            .unwrap_or_else(|| panic!("{code} is missing: {:#}", run["diagnostics"]))["message"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let border = message("FEA_POINT_ON_PART_BORDER");
    let movement = message("FEA_STRUCTURAL_LARGE_MOVEMENT");

    // The criterion changes, the study is not solved again.
    fs::write(
        project.path().join("study.fea"),
        source.replace("maximum = 900 GPa", "maximum = 1 Pa"),
    )
    .unwrap();
    let mut args = vec![
        "reassess",
        "study.fea",
        "--original-definition",
        run["study_definition_digest"].as_str().unwrap(),
        "--result-manifest",
        run["result_manifest_artifact_path"].as_str().unwrap(),
    ];
    let text = output(&project, &args);
    for warning in [&border, &movement] {
        assert_eq!(text.matches(warning.as_str()).count(), 1, "{text}");
    }
    args.push("--json");
    let report: Value = serde_json::from_str(&output(&project, &args)).unwrap();
    assert_eq!(report["assessments"][0]["result"]["status"], "failed");
    assert_eq!(
        report["diagnostics"],
        serde_json::json!([{ "code": "FEA_POINT_ON_PART_BORDER", "message": border }])
    );
    let saved = report["evidence_artifact_path"].as_str().unwrap();
    let saved = fs::read_to_string(project.path().join(saved)).unwrap();
    assert!(!saved.contains("FEA_POINT_ON_PART_BORDER"), "{saved}");
}
