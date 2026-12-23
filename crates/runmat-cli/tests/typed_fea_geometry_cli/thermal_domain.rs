//! A thermal-only study on a `.part` plate, checked and run the way Desktop runs it. The
//! material carries expansion and modulus-temperature coefficients that a thermal step never
//! reads. A model that omits `thermal { reference_temperature = … }` fails the check with the
//! block named; the solver never meshes it.
use super::*;

const PART: &str = r##"part P1 {
  input thickness : length = 0.65 mm
  sketch outline on origin.xy {
    e0 = line(start = [-7 mm, -6 mm], end = [7 mm, -6 mm])
    e1 = line(start = [7 mm, -6 mm], end = [7 mm, 6 mm])
    e2 = line(start = [7 mm, 6 mm], end = [-7 mm, 6 mm])
    e3 = line(start = [-7 mm, 6 mm], end = [-7 mm, -6 mm])
  }
  feature solid = extrude(profile = sketch.outline, distance = input.thickness)
  region sink : face = { select = [feature.solid.face.start], expect = exactly_one }
  region chip : face = { select = [feature.solid.face.end], expect = exactly_one }
  output P1 = { body = feature.solid.body, part_number = "P1", color = "#C2D0D8" }
}
"##;

const PAD_MATERIALS: &str = "material interface_pad = {
    mass_density = 2300 kg/m^3
    thermal = { conductivity = 3 W/m/K, reference_temperature = 296.15 K, modulus_temperature_coefficient = 0 K^-1, specific_heat = 1000 J/kg/K, expansion_coefficient = 0 K^-1 }
}
";

const PAD_STUDY: &str = r#"import { interface_pad } from "./analysis/materials.module"
import { P1 } from "./parts/P1.part"

geometry pad {
    design = P1
    region body : solid { select name "P1"; expect exactly_one }
    region sink : face { select name "sink"; expect exactly_one }
    region chip : face { select name "chip"; expect exactly_one }
}
mesh pad on geometry.pad {
    tetrahedra {
        order = linear
        target_size = 2 mm
    }
}
model conduction {
    DOMAIN
    assign material.interface_pad to geometry.pad.region.body
    constraint spreader {
        thermal.temperature {
            target = geometry.pad.region.sink
            value = 308.15 K
        }
    }
    CHIP
}
study pad_drop {
    geometry = geometry.pad
    mesh = mesh.pad
    model = model.conduction
    analysis temperature { thermal steady {} }
    output temperature = analysis.temperature.field.node.temperature
}
"#;

const CHIP_TEMPERATURE: &str = "constraint processor {
        thermal.temperature {
            target = geometry.pad.region.chip
            value = 313.31 K
        }
    }";
const CHIP_HEAT_FLUX: &str = "load processor {
        thermal.heat_flux {
            target = geometry.pad.region.chip
            value = 5000 W/m^2
        }
    }";

fn pad_project(domain: &str, chip: &str) -> TempDir {
    let project = TempDir::new().unwrap();
    let source_root = project.path().join("src");
    fs::create_dir_all(source_root.join("parts")).unwrap();
    fs::create_dir_all(source_root.join("analysis")).unwrap();
    fs::write(
        project.path().join("runmat.toml"),
        "[package]\nname = \"thermal-pad\"\n\n[sources]\nroots = [\"src\"]\n",
    )
    .unwrap();
    fs::write(source_root.join("parts/P1.part"), PART).unwrap();
    fs::write(source_root.join("analysis/materials.module"), PAD_MATERIALS).unwrap();
    fs::write(
        source_root.join("main.fea"),
        PAD_STUDY.replace("DOMAIN", domain).replace("CHIP", chip),
    )
    .unwrap();
    project
}

#[test]
fn thermal_only_part_study_without_domain_block_fails_the_check_naming_it() {
    for chip in [CHIP_TEMPERATURE, CHIP_HEAT_FLUX] {
        let project = pad_project("", chip);
        let output = runmat(&project, &["check", "src/main.fea", "--json"]);
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!output.status.success(), "check accepted the study: {text}");
        assert!(
            text.contains(
                "model `conduction` declares no `thermal { reference_temperature = <temperature> }` block, which analysis `temperature` reads"
            ),
            "{text}"
        );
    }
}

#[test]
fn thermal_only_part_study_solves_prescribed_temperature_and_heat_flux() {
    for chip in [CHIP_TEMPERATURE, CHIP_HEAT_FLUX] {
        let project = pad_project("thermal { reference_temperature = 296.15 K }", chip);
        let output = runmat(
            &project,
            &["run", "src/main.fea", "--study", "pad_drop", "--json"],
        );
        assert!(
            output.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        // The CAD kernel prints its own transfer banner on stdout before the JSON summary.
        let stdout = String::from_utf8_lossy(&output.stdout);
        let summary_start = stdout
            .find("\n{")
            .map(|index| index + 1)
            .unwrap_or_default();
        let summary: Value = serde_json::from_str(&stdout[summary_start..]).unwrap();
        assert_eq!(summary["root_id"], "pad_drop");
        assert_eq!(summary["procedure"], "thermal_steady");
        assert!(summary["nodes"].as_u64().unwrap() > 0);
    }
}
