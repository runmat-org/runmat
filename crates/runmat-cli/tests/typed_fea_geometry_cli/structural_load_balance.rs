//! A static study on a `.part` plate, checked and run the way Desktop runs it. A pressure written
//! as a `structural.pressure` block loads the plate like `pressure on`: the run reports the
//! integrated force `p A`, which pushes into the loaded face, the loaded area and the face and
//! node counts of every load and support, and the support reactions balance the load. A static
//! step that applies no load fails instead of reporting the unloaded state as a passing result.
//! Every constraint kind and every connector to ground counts in the balance.
use super::*;

const PART: &str = r##"part P2 {
  input thickness : length = 0.75 mm
  sketch outline on origin.xy {
    e0 = line(start = [-7 mm, -6 mm], end = [7 mm, -6 mm])
    e1 = line(start = [7 mm, -6 mm], end = [7 mm, 6 mm])
    e2 = line(start = [7 mm, 6 mm], end = [-7 mm, 6 mm])
    e3 = line(start = [-7 mm, 6 mm], end = [-7 mm, -6 mm])
  }
  feature solid = extrude(profile = sketch.outline, distance = input.thickness)
  region clamp : face = { select = [feature.solid.face.side(outline.e3)], expect = exactly_one }
  region surface : face = { select = [feature.solid.face.end], expect = exactly_one }
  region side_y : face = { select = [feature.solid.face.side(outline.e0)], expect = exactly_one }
  region bottom : face = { select = [feature.solid.face.start], expect = exactly_one }
  output P2 = { body = feature.solid.body, part_number = "P2", color = "#186B64" }
}
"##;

const MATERIALS: &str = "material laminate = {
    mass_density = 1850 kg/m^3
    elastic = { youngs_modulus = 20 GPa, poisson_ratio = 0.18 }
}
";

const STUDY: &str = r#"import { laminate } from "./analysis/materials.module"
import { P2 } from "./parts/P2.part"

geometry plate {
    design = P2
    region body : solid { select name "P2"; expect exactly_one }
    region clamp : face { select name "clamp"; expect exactly_one }
    region surface : face { select name "surface"; expect exactly_one }
    region side_y : face { select name "side_y"; expect exactly_one }
    region bottom : face { select name "bottom"; expect exactly_one }
}
mesh plate on geometry.plate {
    tetrahedra {
        order = quadratic
        target_size = 2 mm
    }
}
model supported {
    assign material.laminate to geometry.plate.region.body
    HOLD
    LOAD
}
study screen {
    geometry = geometry.plate
    mesh = mesh.plate
    model = model.supported
    analysis bend { structural static {} }
    output peak = max(magnitude(analysis.bend.field.node.displacement), over = geometry.plate.region.body)
    assessment deflection_screen {
        value = output.peak
        maximum = 0.10 mm
        evidence = authored_samples
    }
}
"#;

const PRESSURE_BLOCK: &str = "load fixture {
        structural.pressure {
            target = geometry.plate.region.surface
            value = 1 kPa
        }
    }";

const CLAMP: &str = "constraint mounting {
        structural.fixed { target = geometry.plate.region.clamp }
    }";

/// Holds the plate in its plane and leaves it free along z.
const GUIDES: &str = "constraint guide_x {
        structural.normal_displacement { target = geometry.plate.region.clamp; value = 0 mm }
    }
    constraint guide_y {
        structural.symmetry { target = geometry.plate.region.side_y }
    }";

const BED: &str = "connector bed {
        surface_normal_foundation { target = geometry.plate.region.bottom; modulus = 1e9 N/m^3 }
    }";

const PLATE_AREA_M2: f64 = 14.0e-3 * 12.0e-3;

fn plate_project(load: &str) -> TempDir {
    held_plate_project(CLAMP, load)
}

fn held_plate_project(hold: &str, load: &str) -> TempDir {
    let project = TempDir::new().unwrap();
    let source_root = project.path().join("src");
    fs::create_dir_all(source_root.join("parts")).unwrap();
    fs::create_dir_all(source_root.join("analysis")).unwrap();
    fs::write(
        project.path().join("runmat.toml"),
        "[package]\nname = \"plate-load-balance\"\n\n[sources]\nroots = [\"src\"]\n",
    )
    .unwrap();
    fs::write(source_root.join("parts/P2.part"), PART).unwrap();
    fs::write(source_root.join("analysis/materials.module"), MATERIALS).unwrap();
    fs::write(
        source_root.join("main.fea"),
        STUDY.replace("HOLD", hold).replace("LOAD", load),
    )
    .unwrap();
    project
}

fn run(project: &TempDir) -> (std::process::Output, String) {
    let output = runmat(
        project,
        &["run", "src/main.fea", "--study", "screen", "--json"],
    );
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output, text)
}

pub(super) fn json_summary(output: &std::process::Output) -> Value {
    // The CAD kernel prints its own transfer banner on stdout before the JSON summary.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let summary_start = stdout
        .find("\n{")
        .map(|index| index + 1)
        .unwrap_or_default();
    serde_json::from_str(&stdout[summary_start..]).unwrap()
}

fn balance_of(project: &TempDir) -> Value {
    let (output, text) = run(project);
    assert!(output.status.success(), "{text}");
    json_summary(&output)["load_balance"][0].clone()
}

/// Force along `axis` that the constraint or connector `name` exerts on the structure.
pub(super) fn held_by(balance: &Value, name: &str, axis: usize) -> f64 {
    balance["supports"]
        .as_array()
        .unwrap()
        .iter()
        .find(|support| support["constraint_id"] == name)
        .unwrap_or_else(|| panic!("`{name}` is not listed: {balance:#}"))["reaction_force_n"][axis]
        .as_f64()
        .unwrap()
}

fn assert_balanced(balance: &Value) {
    assert!(
        balance["relative_residual"].as_f64().unwrap() <= 1.0e-6,
        "{balance:#}"
    );
}

pub(super) fn close(actual: f64, expected: f64, relative: f64) -> bool {
    (actual - expected).abs() <= relative * expected.abs()
}

#[test]
fn structural_pressure_block_applies_p_times_area_and_the_reactions_balance_it() {
    let project = plate_project(PRESSURE_BLOCK);
    let (output, text) = run(&project);
    assert!(output.status.success(), "{text}");
    let summary = json_summary(&output);

    let pressure_pa = 1.0e3;
    let area_m2 = 14.0e-3 * 12.0e-3;
    let balance = &summary["load_balance"][0];
    assert_eq!(balance["step"], "bend", "{summary:#}");
    let load = &balance["loads"][0];
    assert_eq!(load["load_id"], "load.fixture");
    assert_eq!(load["kind"], "pressure");
    assert_eq!(load["region_id"], "surface");
    assert!(
        close(load["loaded_area_m2"].as_f64().unwrap(), area_m2, 1.0e-9),
        "{load:#}"
    );
    assert!(
        close(
            load["integrated_magnitude_n"].as_f64().unwrap(),
            pressure_pa * area_m2,
            1.0e-9
        ),
        "{load:#}"
    );
    // The plate is extruded along +z, so its end face is the top face with outward normal +z.
    // A positive pressure pushes into that face: the net force is -p A along z.
    let net = &load["net_force_n"];
    let net_z = net[2].as_f64().unwrap();
    assert!(close(net_z, -pressure_pa * area_m2, 1.0e-9), "{load:#}");
    assert!(net[0].as_f64().unwrap().abs() <= 1.0e-12 && net[1].as_f64().unwrap().abs() <= 1.0e-12);
    assert!(load["face_count"].as_u64().unwrap() > 0);
    assert!(load["node_count"].as_u64().unwrap() > load["face_count"].as_u64().unwrap());

    let support = &balance["supports"][0];
    assert_eq!(support["constraint_id"], "mounting");
    assert!(support["face_count"].as_u64().unwrap() > 0, "{support:#}");
    assert!(support["node_count"].as_u64().unwrap() > 0, "{support:#}");
    // The support reaction is equal and opposite to the applied load: +p A along z.
    assert!(
        close(
            support["reaction_force_n"][2].as_f64().unwrap(),
            pressure_pa * area_m2,
            1.0e-6
        ),
        "{balance:#}"
    );
    assert!(
        balance["relative_residual"].as_f64().unwrap() <= 1.0e-6,
        "{balance:#}"
    );

    let assessment = &summary["assessments"][0];
    assert!(
        assessment["result"]["measured"]["value_si"]
            .as_f64()
            .unwrap()
            > 0.0,
        "{assessment:#}"
    );
}

#[test]
fn static_study_that_applies_no_load_fails_instead_of_passing_at_zero() {
    let project = plate_project("");
    let (output, text) = run(&project);
    assert!(!output.status.success(), "an unloaded study passed: {text}");
    assert!(
        text.contains("static step `bend` applies no load"),
        "{text}"
    );
}

#[test]
fn prescribed_and_normal_displacement_supports_count_in_the_balance() {
    let force = 1.0e3 * PLATE_AREA_M2;
    for floor in [
        "structural.normal_displacement { target = geometry.plate.region.bottom; value = 0 mm }",
        "structural.prescribed { target = geometry.plate.region.bottom; frame = global; uz = 0 mm }",
    ] {
        let hold = format!("{GUIDES}\n    constraint floor {{ {floor} }}");
        let balance = balance_of(&held_plate_project(&hold, PRESSURE_BLOCK));
        assert!(
            close(held_by(&balance, "floor", 2), force, 1.0e-6),
            "{balance:#}"
        );
        assert_balanced(&balance);
    }
}

#[test]
fn a_foundation_that_carries_the_whole_load_leaves_no_residual() {
    let project = held_plate_project(&format!("{GUIDES}\n    {BED}"), PRESSURE_BLOCK);
    let balance = balance_of(&project);
    // The guides hold nothing along z, so the foundation carries all of p A.
    let force = 1.0e3 * PLATE_AREA_M2;
    assert!(
        close(held_by(&balance, "bed", 2), force, 1.0e-6),
        "{balance:#}"
    );
    assert_balanced(&balance);
    let bed = balance["supports"].as_array().unwrap().last().unwrap();
    assert_eq!(bed["constraint_id"], "bed");
    assert_eq!(bed["face_count"], 1, "{bed:#}");
    assert!(bed["node_count"].as_u64().unwrap() > 100, "{bed:#}");

    let output = runmat(&project, &["run", "src/main.fea", "--study", "screen"]);
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{text}");
    assert!(text.contains("support bed (bend): reaction ["), "{text}");
}

#[test]
fn a_clamp_and_a_foundation_share_the_load() {
    let hold = format!("{CLAMP}\n    {BED}");
    let balance = balance_of(&held_plate_project(&hold, PRESSURE_BLOCK));
    let force = 1.0e3 * PLATE_AREA_M2;
    let clamp = held_by(&balance, "mounting", 2);
    let bed = held_by(&balance, "bed", 2);
    assert!(bed > 0.01 * force, "{balance:#}");
    assert!(close(clamp + bed, force, 1.0e-6), "{balance:#}");
    assert_balanced(&balance);
}

#[test]
fn a_plate_pushed_onto_a_foundation_balances_without_a_load() {
    let push = "constraint push {
        structural.prescribed { target = geometry.plate.region.surface; frame = global; uz = -0.0001 mm }
    }";
    let hold = format!("{GUIDES}\n    {push}\n    {BED}");
    let balance = balance_of(&held_plate_project(&hold, ""));
    // k A u; the plate itself is more than 10000 times stiffer than the foundation.
    let force = 1.0e9 * PLATE_AREA_M2 * 1.0e-7;
    assert!(
        close(held_by(&balance, "bed", 2), force, 1.0e-3),
        "{balance:#}"
    );
    assert!(
        close(held_by(&balance, "push", 2), -force, 1.0e-3),
        "{balance:#}"
    );
    assert_balanced(&balance);
}

/// The published portal frame with `connector` added to its two fixed footings.
fn frame_balance(connector: &str) -> Value {
    let examples =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/simulation/examples");
    let project = TempDir::new().unwrap();
    let source_root = project.path().join("src");
    fs::create_dir_all(source_root.join("geometry")).unwrap();
    fs::write(
        project.path().join("runmat.toml"),
        "[package]\nname = \"frame-load-balance\"\n\n[sources]\nroots = [\"src\"]\n",
    )
    .unwrap();
    for file in [
        "portal-frame.materials.module",
        "geometry/portal-frame.step",
    ] {
        fs::copy(examples.join(file), source_root.join(file)).unwrap();
    }
    let study = fs::read_to_string(examples.join("portal-frame.fea")).unwrap();
    let held = study.replace(
        "    load wind {",
        &format!("    {connector}\n    load wind {{"),
    );
    assert_ne!(held, study);
    fs::write(source_root.join("main.fea"), held).unwrap();
    let output = runmat(&project, &["run", "src/main.fea", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    json_summary(&output)["load_balance"][0].clone()
}

#[test]
fn a_ground_spring_counts_and_a_spring_between_two_points_adds_nothing() {
    let wind = 10.0e3;
    let stayed = frame_balance(
        "connector stay { isotropic_ground_spring { target = geometry.frame.region.left_top; stiffness = 1000000 N/m } }",
    );
    let stay = held_by(&stayed, "stay", 0);
    assert!(stay < -0.01 * wind, "{stayed:#}");
    assert_eq!(
        stayed["supports"].as_array().unwrap().last().unwrap()["face_count"],
        1,
        "{stayed:#}"
    );
    let footings = held_by(&stayed, "left_footing", 0) + held_by(&stayed, "right_footing", 0);
    assert!(close(stay + footings, -wind, 1.0e-6), "{stayed:#}");
    assert_balanced(&stayed);

    let braced = frame_balance(
        "connector brace { axial_spring { primary = geometry.frame.region.left_top; secondary = geometry.frame.region.right_base; stiffness = 1000000 N/m } }",
    );
    // The brace pulls on the frame's own corner and footing, so the footings carry all the wind.
    assert_eq!(
        braced["supports"].as_array().unwrap().len(),
        2,
        "{braced:#}"
    );
    let footings = held_by(&braced, "left_footing", 0) + held_by(&braced, "right_footing", 0);
    assert!(close(footings, -wind, 1.0e-6), "{braced:#}");
    assert_balanced(&braced);
}

/// The plate heated by 80 K with both ends clamped by one constraint, or by one for each end.
#[test]
fn a_heated_plate_clamped_at_both_ends_balances() {
    const HEAT: &str = "load hot { temperature_field on geometry.plate.region.body = 373.15 K }";
    const DOMAINS: &str = "thermal { reference_temperature = 293.15 K }
    thermomechanical { reference_temperature = 293.15 K }";
    let far_end = CLAMP
        .replace("mounting", "far_mounting")
        .replace("region.clamp", "region.far_end");
    // E at 373.15 K is half of 20 GPa, and E alpha dT acts on 12 mm x 0.75 mm.
    let wall_n = 10.0e9 * 1.2e-5 * 80.0 * 12.0e-3 * 0.75e-3;
    const NEXT: &str = "expect = exactly_one }\n  region surface";
    let near_side = "feature.solid.face.side(outline.e3)";
    let far_side = "feature.solid.face.side(outline.e1)";
    for (hold, two) in [
        (format!("{CLAMP}\n{far_end}"), true),
        (CLAMP.to_owned(), false),
    ] {
        let project = held_plate_project(&format!("{DOMAINS}\n{hold}"), HEAT);
        let source = project.path().join("src");
        let edit = |file: &str, from: &str, to: &str| {
            let path = source.join(file);
            let text = fs::read_to_string(&path).unwrap();
            assert!(text.contains(from), "{from}");
            fs::write(path, text.replace(from, to)).unwrap();
        };
        if two {
            edit(
                "parts/P2.part",
                NEXT,
                &format!("expect = exactly_one }}\n  region far_end : face = {{ select = [{far_side}], {NEXT}"),
            );
            edit(
                "main.fea",
                "    region surface",
                "    region far_end : face { select name \"far_end\"; expect exactly_one }\n    region surface",
            );
        } else {
            edit(
                "parts/P2.part",
                &format!("[{near_side}], expect = exactly_one"),
                &format!("[{near_side}, {far_side}], expect = one_or_more"),
            );
            edit(
                "main.fea",
                "name \"clamp\"; expect exactly_one",
                "name \"clamp\"; expect one_or_more",
            );
        }
        edit(
            "main.fea",
            "structural static {}",
            "thermomechanical steady {}",
        );
        edit(
            "analysis/materials.module",
            "poisson_ratio = 0.18 }",
            "poisson_ratio = 0 }
    thermal = {
        reference_temperature = 293.15 K
        modulus_temperature_coefficient = -0.00625 K^-1
        conductivity = 45 W/m/K
        specific_heat = 500 J/kg/K
        expansion_coefficient = 0.000012 K^-1
    }",
        );
        let (output, text) = run(&project);
        assert!(output.status.success(), "{text}");
        let balance = &json_summary(&output)["load_balance"][0];
        assert!(
            balance["relative_residual"].as_f64().unwrap() < 1.0e-9,
            "{balance:#}"
        );
        if two {
            assert!(close(held_by(balance, "mounting", 0).abs(), wall_n, 1.0e-3));
        }
    }
}
