//! A thermal analysis reads the model's `thermal { reference_temperature = … }` block. A model
//! without it fails the check with the block named; the solver never sees the study. A model
//! with it realizes as a thermal-only model, whatever coupling coefficients its material carries.
pub mod support;
use runmat_analysis_language::*;
use support::{source_module, TestHost};

const MATERIALS: &str = "material interface_pad = {
    mass_density = 2300 kg/m^3
    thermal = { conductivity = 3 W/m/K, reference_temperature = 296.15 K, modulus_temperature_coefficient = 0 K^-1, specific_heat = 1000 J/kg/K, expansion_coefficient = 0 K^-1 }
}
";

const TWO_TEMPERATURES: &str = r#"
import { interface_pad } from "./materials.module"
geometry pad {
    file = "./geometry/pad.step"
    units = mm
    region body : solid { select name "pad"; expect exactly_one }
    region sink : face { select name "sink"; expect exactly_one }
    region chip : face { select name "chip"; expect exactly_one }
}
mesh pad on geometry.pad {
    tetrahedra {
        order = linear
        target_size = 0.65 mm
    }
}
model conduction {
    DOMAIN
    assign material.interface_pad to geometry.pad.region.body
    constraint spreader {
        thermal.temperature { target = geometry.pad.region.sink; value = 308.15 K }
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
        thermal.temperature { target = geometry.pad.region.chip; value = 313.31 K }
    }";
const CHIP_HEAT_FLUX: &str = "load processor {
        thermal.heat_flux { target = geometry.pad.region.chip; value = 5000 W/m^2 }
    }";
const DOMAIN: &str = "thermal { reference_temperature = 296.15 K }";

fn check(chip: &str, domain: &str) -> CheckedFeaProgram {
    let host = TestHost::default()
        .with_materials(MATERIALS)
        .with_named_geometry(
            "project/geometry/pad.step",
            9,
            &[("solid", "pad"), ("face", "sink"), ("face", "chip")],
        );
    let source = TWO_TEMPERATURES
        .replace("DOMAIN", domain)
        .replace("CHIP", chip);
    FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", &source, 1),
        },
    })
}

#[test]
fn thermal_study_without_thermal_domain_block_fails_the_check_naming_the_block() {
    for chip in [CHIP_TEMPERATURE, CHIP_HEAT_FLUX] {
        let checked = check(chip, "");
        assert!(
            !checked.is_valid(),
            "a thermal study without `thermal {{ … }}` checked"
        );
        let messages = checked
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.as_str())
            .collect::<Vec<_>>();
        assert!(
            messages.iter().any(|message| message.contains(
                "model `conduction` declares no `thermal { reference_temperature = <temperature> }` block, which analysis `temperature` reads"
            )),
            "{messages:#?}"
        );
    }
}

#[test]
fn thermal_study_with_thermal_domain_block_realizes_thermal_only() {
    for chip in [CHIP_TEMPERATURE, CHIP_HEAT_FLUX] {
        let checked = check(chip, DOMAIN);
        assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
        let resolved = checked
            .resolve_study("project/main.fea", "pad_drop")
            .unwrap();
        let realized = resolved
            .study
            .realize_with_models(&resolved.models, &resolved.geometry, &[])
            .unwrap();
        let model = &realized.model;
        assert!(model.thermal.is_some());
        // The material's expansion and modulus-temperature coefficients add no coupled physics.
        assert!(model.thermo_mechanical.is_none());
        assert!(model.electromagnetic.is_none());
    }
}
