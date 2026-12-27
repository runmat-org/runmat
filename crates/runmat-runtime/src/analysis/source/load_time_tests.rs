//! The notices about loads for a study whose sequence has several steps.
use std::fs;

use runmat_analysis_fea::admission::{load_time_notices, LoadTimeNotice};
use tempfile::tempdir;

use super::check_fea_path_in_root;

const SOURCE: &str = r#"
import { steel } from "./materials.module"

geometry block {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
    region body : solid { select result; expect exactly_one }
}
mesh block on geometry.block {
    tetrahedra {
        order = linear
        target_size = 0.5 m
        maximum_deviation = 0.01 m
    }
}
model block {
    assign material.steel to geometry.block.region.body
    thermal { reference_temperature = 293.15 K }
    signal source : heat_generation_density over time {
        samples = [SAMPLES]
        interpolation = left_endpoint
        extrapolation = reject
    }
    excitation heater { heat_generation { target = geometry.block.region.body; signal = signal.source } }
    load_case heated { include excitation.heater }
    initial cold { thermal.temperature { target = geometry.block.region.body; uniform = 300 K } }
}
study block {
    geometry = geometry.block
    mesh = mesh.block
    model = model.block
    analysis heat {
        thermal transient {
            start_time = 0 s
            end_time = 10 s
            time_step = 1 s
        }
    }
    output temperature = analysis.heat.field.node.temperature
}
"#;

#[test]
fn a_load_of_several_steps_has_one_notice_with_all_its_jumps() {
    let _filesystem = runmat_filesystem::provider_override_lock();
    let folder = tempdir().unwrap();
    // 30 jumps, none on a whole second.
    let samples = (0..30)
        .map(|index| {
            format!(
                "{{ at = {} s, value = {} W/m^3 }}",
                0.1 + 0.32 * f64::from(index),
                index % 2
            )
        })
        .collect::<Vec<_>>();
    let samples = format!(
        "{{ at = 0 s, value = 1 W/m^3 }}, {}, {{ at = 20 s, value = 0 W/m^3 }}",
        samples.join(", ")
    );
    let path = folder.path().join("main.fea");
    fs::write(&path, SOURCE.replace("SAMPLES", &samples)).unwrap();
    fs::write(
        folder.path().join("materials.module"),
        "material steel = {\n    mass_density = 7850 kg/m^3\n    thermal = { reference_temperature = 293.15 K, modulus_temperature_coefficient = 0 K^-1, conductivity = 45 W/m/K, specific_heat = 500 J/kg/K, expansion_coefficient = 0 K^-1 }\n}\n",
    )
    .unwrap();
    let program = check_fea_path_in_root(folder.path(), &path).unwrap();
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let resolved = program.resolve_study("main.fea", "block").unwrap();
    let mut realized = resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .unwrap();
    assert_eq!(load_time_notices(&realized), [], "30 jumps are not many");

    let mut second = realized.sequence.steps[0].clone();
    second.step_id = runmat_analysis_core::ProcedureStepId("second".into());
    realized.sequence.steps.push(second);
    let expected = LoadTimeNotice::AddsSteps {
        load: "heater".into(),
        changes: 60,
    };
    assert_eq!(load_time_notices(&realized), [expected]);
}
