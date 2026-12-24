//! A static study on a `.part` plate, checked and run the way Desktop runs it. A pressure written
//! as a `structural.pressure` block loads the plate like `pressure on`: the run reports the
//! integrated force `p A`, which pushes into the loaded face, the loaded area and the face and
//! node counts of every load and support, and the support reactions balance the load. A static
//! step that applies no load fails instead of reporting the unloaded state as a passing result.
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
}
mesh plate on geometry.plate {
    tetrahedra {
        order = quadratic
        target_size = 2 mm
    }
}
model supported {
    assign material.laminate to geometry.plate.region.body
    constraint mounting {
        structural.fixed { target = geometry.plate.region.clamp }
    }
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

fn plate_project(load: &str) -> TempDir {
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
    fs::write(source_root.join("main.fea"), STUDY.replace("LOAD", load)).unwrap();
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

fn close(actual: f64, expected: f64, relative: f64) -> bool {
    (actual - expected).abs() <= relative * expected.abs()
}

#[test]
fn structural_pressure_block_applies_p_times_area_and_the_reactions_balance_it() {
    let project = plate_project(PRESSURE_BLOCK);
    let (output, text) = run(&project);
    assert!(output.status.success(), "{text}");
    // The CAD kernel prints its own transfer banner on stdout before the JSON summary.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let summary_start = stdout
        .find("\n{")
        .map(|index| index + 1)
        .unwrap_or_default();
    let summary: Value = serde_json::from_str(&stdout[summary_start..]).unwrap();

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
