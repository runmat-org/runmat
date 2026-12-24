//! Studies on a bent sheet that has a flat pattern, checked and run the way Desktop runs them. The
//! flat pattern is the folded sheet drawn a second time, so a study solves the folded sheet alone,
//! also where its regions take every solid and every face: the weight is the folded sheet's, and no
//! part of the result sits at the air's temperature.
use super::*;

const PART: &str = r##"part sheet {
    sketch s1 on origin.zx {
        up = line(start = [0 mm, 30 mm], end = [0 mm, 0 mm])
        base = line(start = [0 mm, 0 mm], end = [50 mm, 0 mm])
    }
    feature base = sheet_metal.base_flange(
        profile = sketch.s1,
        depth = 40 mm,
        rules = { thickness = 2 mm, bend_radius = 2 mm, rule = k_factor(k = 0.44) },
    )
    feature flat = sheet_metal.flat_pattern(fixed_face = feature.base.face.sheet(base, ordinal = 0))
    region heated : face = { select = [feature.base.face.sheet(up, ordinal = 0)], expect = one_or_more }
}
"##;

const PAIR: &str = r#"import { sheet } from "./sheet.part"

assembly pair {
    instance one : sheet
    instance two : sheet = {
        placement = offset(translation = [0 mm, 200 mm, 0 mm])
    }
}
"#;

const MATERIALS: &str = "material steel = {
    mass_density = 7850 kg/m^3
    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
    thermal = { conductivity = 45 W/m/K, reference_temperature = 298.15 K, modulus_temperature_coefficient = 0 K^-1, specific_heat = 470 J/kg/K, expansion_coefficient = 0.000012 K^-1 }
}
";

const STUDY: &str = r#"import { steel } from "./materials.module"
import { DESIGN } from "./FILE"

geometry g {
    design = DESIGN
    region body : solid { select result; expect one_or_more }
    region heated : face { select name "heated"; expect one_or_more }
    region outside : face { select result; expect one_or_more }
}
mesh m on geometry.g {
    tetrahedra {
        order = linear
        target_size = 8 mm
    }
}
model cooled {
    thermal { reference_temperature = 298.15 K }
    assign material.steel to geometry.g.region.body
    load heater {
        thermal.heat_flux {
            target = geometry.g.region.heated
            value = 5000 W/m^2
        }
    }
    load air {
        thermal.convection {
            target = geometry.g.region.outside
            ambient_temperature = 298.15 K
            coefficient = 25 W/m^2/K
        }
    }
}
model held {
    assign material.steel to geometry.g.region.body
    constraint held {
        structural.fixed { target = geometry.g.region.outside }
    }
    load weight {
        body_force on geometry.g.region.body = [0, 0, -77] kN/m^3
    }
    load_case one { include load.weight }
}
study heat {
    geometry = geometry.g
    mesh = mesh.m
    model = model.cooled
    analysis heat { thermal steady {} }
    output coolest = min(analysis.heat.field.node.temperature, over = geometry.g.region.body)
    assessment coolest {
        value = output.coolest
        minimum = 300 K
        evidence = authored_samples
    }
}
study weight {
    geometry = geometry.g
    mesh = mesh.m
    model = model.held
    analysis rest { structural static {} }
    output displacement = analysis.rest.field.node.displacement
}
"#;

/// The folded sheet: 40 mm deep, legs of 30 mm and 50 mm on its outer side, 2 mm thick, bent at an
/// inner radius of 2 mm.
fn sheet_volume_m3() -> f64 {
    40.0e-9
        * (2.0 * (26.0 + 46.0) + std::f64::consts::FRAC_PI_4 * (4.0f64.powi(2) - 2.0f64.powi(2)))
}

fn summary(design: &str, file: &str, study: &str) -> Value {
    let project = TempDir::new().unwrap();
    for (name, text) in [
        ("sheet.part", PART.to_owned()),
        ("pair.assembly", PAIR.to_owned()),
        ("materials.module", MATERIALS.to_owned()),
        (
            "main.fea",
            STUDY.replace("DESIGN", design).replace("FILE", file),
        ),
    ] {
        fs::write(project.path().join(name), text).unwrap();
    }
    let output = runmat(&project, &["run", "main.fea", "--study", study, "--json"]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The CAD kernel prints its own transfer banner on stdout before the JSON summary.
    let start = stdout.find("\n{").map_or(0, |index| index + 1);
    serde_json::from_str(&stdout[start..]).unwrap()
}

fn weight_n(design: &str, file: &str) -> f64 {
    let summary = summary(design, file, "weight");
    -summary["load_balance"][0]["loads"][0]["net_force_n"][2]
        .as_f64()
        .unwrap_or_else(|| panic!("{summary:#}"))
}

fn coolest_k(design: &str, file: &str) -> f64 {
    let summary = summary(design, file, "heat");
    summary["assessments"][0]["result"]["measured"]["value_si"]
        .as_f64()
        .unwrap_or_else(|| panic!("{summary:#}"))
}

/// 317.8 K on the folded sheet; a flat pattern left in the study would sit at 298.15 K.
fn assert_coolest(coolest: f64) {
    assert!((coolest - 317.8).abs() < 0.5, "{coolest} K");
}

fn assert_weight(weight: f64, sheets: f64) {
    let expected = 77.0e3 * sheet_volume_m3() * sheets;
    assert!(
        (weight / expected - 1.0).abs() < 1.0e-3,
        "{weight} N is not {expected} N"
    );
}

#[test]
fn a_heat_study_on_a_part_leaves_its_flat_pattern_out() {
    assert_coolest(coolest_k("sheet", "sheet.part"));
}

#[test]
fn a_weight_on_a_part_leaves_its_flat_pattern_out() {
    assert_weight(weight_n("sheet", "sheet.part"), 1.0);
}

#[test]
fn studies_on_an_assembly_leave_its_parts_flat_patterns_out() {
    assert_weight(weight_n("pair", "pair.assembly"), 2.0);
    assert_coolest(coolest_k("pair", "pair.assembly"));
}
