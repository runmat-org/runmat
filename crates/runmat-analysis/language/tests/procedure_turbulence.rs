pub mod support;
use runmat_analysis_core::{FluidTurbulence, InletLengthScale, ProcedureSettings, TurbulenceModel};
use runmat_analysis_language::*;
use support::{source_module, TestHost};

fn check(procedure: &str) -> CheckedFeaProgram {
    let source = format!(
        r#"
geometry part {{
    construct {{
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }}
}}
mesh part on geometry.part {{
    tetrahedra {{ order = linear
        target_size = 0.5 m
        maximum_deviation = 0.01 m }}
}}
model physics {{ }}
study response {{
    geometry = geometry.part
    mesh = mesh.part
    model = model.physics
    analysis flow {{
        {procedure}
    }}
}}
"#
    );
    FeaCompiler::new(&TestHost::default()).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", &source, 1),
        },
    })
}

fn turbulence(checked: &CheckedFeaProgram) -> Option<FluidTurbulence> {
    checked.studies.values().next().unwrap().sequence.steps[0].fluid_turbulence()
}

#[test]
fn a_steady_fluid_step_is_laminar_without_a_turbulence_block() {
    let checked = check("fluid steady {}");
    assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
    assert_eq!(turbulence(&checked), None);
    assert_eq!(
        checked.studies.values().next().unwrap().sequence.steps[0].settings,
        ProcedureSettings::None
    );
}

#[test]
fn the_turbulence_block_sets_the_model_and_its_inlet_defaults() {
    let checked = check("fluid steady { turbulence { model = k_omega_sst } }");
    assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
    assert_eq!(turbulence(&checked), Some(FluidTurbulence::k_omega_sst()));
    assert_eq!(
        FluidTurbulence::k_omega_sst().inlet_length_scale,
        InletLengthScale::InletArea
    );

    let checked = check(
        "fluid steady { turbulence { model = k_omega_sst\ninlet_intensity = 0.02\ninlet_hydraulic_diameter = 10 mm } }",
    );
    assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
    let t = turbulence(&checked).unwrap();
    assert_eq!(t.model, TurbulenceModel::KOmegaSst);
    assert_eq!(t.inlet_intensity, 0.02);
    assert_eq!(
        t.inlet_length_scale,
        InletLengthScale::HydraulicDiameter { metres: 0.01 }
    );

    let checked =
        check("fluid steady { turbulence { model = k_omega_sst\ninlet_length_scale = 0.7 mm } }");
    assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
    let InletLengthScale::Length { metres } = turbulence(&checked).unwrap().inlet_length_scale
    else {
        panic!("length scale");
    };
    assert!((metres - 7e-4).abs() < 1e-15);
}

#[test]
fn invalid_turbulence_blocks_are_refused_with_their_reason() {
    for (procedure, reason) in [
        ("fluid steady { turbulence { model = k_epsilon } }", "model = k_omega_sst"),
        (
            "fluid steady { turbulence { model = k_omega_sst\ninlet_intensity = 1.5 } }",
            "inlet_intensity",
        ),
        (
            "fluid steady { turbulence { model = k_omega_sst\ninlet_length_scale = 1 mm\ninlet_hydraulic_diameter = 1 mm } }",
            "not both",
        ),
        (
            "fluid steady { turbulence { model = k_omega_sst\nwall_function = log } }",
            "`turbulence` takes",
        ),
        (
            "fluid transient { start_time = 0 s\nend_time = 1 s\ntime_step = 0.5 s\nturbulence { model = k_omega_sst } }",
            "`fluid steady`",
        ),
    ] {
        let checked = check(procedure);
        assert!(!checked.is_valid(), "{procedure}");
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|d| d.message.contains(reason)),
            "{procedure}: {:#?}",
            checked.diagnostics
        );
    }
}
