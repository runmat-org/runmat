pub mod support;

use runmat_analysis_core::{
    IndependentDomain, MaterialPlasticModel, StructuralImpactSettings, STANDARD_GRAVITY_M_PER_S2,
};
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
study fall {{
    geometry = geometry.part
    mesh = mesh.part
    model = model.physics
    analysis drop {{ {procedure} }}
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

fn impact(members: &str) -> String {
    format!("structural impact {{\n end_time = 2 ms\n output_interval = 0.02 ms\n {members}\n }}")
}

fn settings(program: &CheckedFeaProgram) -> (StructuralImpactSettings, IndependentDomain) {
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let study = program.studies.values().next().unwrap();
    let step = &study.sequence.steps[0];
    (
        step.structural_impact_settings().unwrap(),
        step.independent_domain.clone(),
    )
}

#[test]
fn a_height_gives_the_speed_of_a_free_fall_along_down() {
    let (settings, domain) = settings(&check(&impact(
        "drop {\n height = 1 m\n down = [0, -3, -4]\n friction = 0.3\n }\n part_contact { friction = 0.2 }",
    )));
    let drop = settings.drop.unwrap();
    assert!((drop.speed_m_per_s - (2.0 * STANDARD_GRAVITY_M_PER_S2).sqrt()).abs() < 1e-12);
    assert_eq!(drop.down, [0.0, -0.6, -0.8]);
    assert_eq!(drop.friction, 0.3);
    assert_eq!(settings.part_contact_friction, Some(0.2));
    assert_eq!(settings.added_mass_limit, 0.0);
    let IndependentDomain::TimeSeconds {
        end,
        interval_count,
        ..
    } = domain
    else {
        panic!("{domain:?}")
    };
    assert!((end - 2e-3).abs() < 1e-15);
    assert_eq!(interval_count, 100);
}

#[test]
fn a_speed_replaces_the_height_and_contact_is_optional() {
    let (settings, _) = settings(&check(&impact(
        "added_mass_limit = 0.01\n drop {\n speed = 5 m/s\n down = [0, 0, -1]\n gravity = 0 m/s^2\n }",
    )));
    let drop = settings.drop.unwrap();
    assert_eq!((drop.speed_m_per_s, drop.gravity_m_per_s2), (5.0, 0.0));
    assert_eq!(settings.part_contact_friction, None);
    assert_eq!(settings.added_mass_limit, 0.01);
}

#[test]
fn mistakes_are_reported() {
    let down = "down = [0, 0, -1]";
    for members in [
        format!("drop {{\n {down}\n }}"),
        format!("drop {{\n height = 1 m\n speed = 1 m/s\n {down}\n }}"),
        format!("drop {{\n height = 1 s\n {down}\n }}"),
        format!("drop {{\n height = -1 m\n {down}\n }}"),
        format!("drop {{\n height = 1 m\n {down}\n friction = -0.1\n }}"),
        format!("drop {{\n height = 1 m\n {down}\n bounce = 1\n }}"),
        "drop {\n height = 1 m\n }".into(),
        "drop {\n height = 1 m\n down = [0, 0, 0]\n }".into(),
        "floor { friction = 0.3 }".into(),
        "added_mass_limit = 2".into(),
    ] {
        assert!(!check(&impact(&members)).is_valid(), "accepted {members}");
    }
    for procedure in [
        "structural impact {\n end_time = 2 ms\n }",
        "structural impact {\n end_time = 2 ms\n output_interval = 0.3 ms\n }",
    ] {
        assert!(!check(procedure).is_valid(), "accepted {procedure}");
    }
}

fn material(plastic: &str, thermal: &str) -> CheckedFeaProgram {
    let module = format!(
        "material alloy = {{\n mass_density = 2700 kg/m^3\n elastic = {{\n youngs_modulus = 69 GPa\n poisson_ratio = 0.33\n }}\n plastic = {{\n {plastic}\n }}\n {thermal}\n}}\n"
    );
    let host = TestHost::default().with_module("project/materials.module", &module, 2);
    FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module(
                "project/main.fea",
                "import { alloy } from \"./materials.module\"\n",
                1,
            ),
        },
    })
}

const COWPER_SYMONDS: &str = "law = cowper_symonds\n yield_stress = 276 MPa\n isotropic_hardening_modulus = 640 MPa\n reference_strain_rate = 6500 Hz\n rate_exponent = 4";
const JOHNSON_COOK: &str = "law = johnson_cook\n yield_stress = 324 MPa\n hardening_coefficient = 114 MPa\n hardening_exponent = 0.42\n rate_coefficient = 0.002\n reference_strain_rate = 1 Hz";
const SOFTENING: &str =
    "thermal_exponent = 1.34\n reference_temperature = 293 K\n melting_temperature = 925 K";
const THERMAL: &str = "thermal = {\n conductivity = 167 W/m/K\n specific_heat = 896 J/kg/K\n expansion_coefficient = 23e-6 K^-1\n reference_temperature = 293 K\n modulus_temperature_coefficient = 0 K^-1\n }";

#[test]
fn rate_dependent_laws_lower_their_constants() {
    let program = material(COWPER_SYMONDS, "");
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let Some(MaterialPlasticModel::CowperSymonds {
        reference_strain_rate_per_s,
        rate_exponent,
        ..
    }) = program.materials.values().next().unwrap().plastic.clone()
    else {
        panic!("not a Cowper-Symonds law")
    };
    assert_eq!((reference_strain_rate_per_s, rate_exponent), (6500.0, 4.0));

    let program = material(&format!("{JOHNSON_COOK}\n {SOFTENING}"), THERMAL);
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let Some(MaterialPlasticModel::JohnsonCook {
        hardening_exponent,
        softening: Some(softening),
        ..
    }) = program.materials.values().next().unwrap().plastic.clone()
    else {
        panic!("not a Johnson-Cook law with softening")
    };
    assert_eq!(hardening_exponent, 0.42);
    assert_eq!(softening.specific_heat_j_per_kgk, 896.0);
    assert_eq!(softening.heat_fraction, 0.9);
    assert!(material(JOHNSON_COOK, "").is_valid());
}

#[test]
fn softening_needs_its_constants_and_a_specific_heat() {
    for (plastic, thermal) in [
        (format!("{JOHNSON_COOK}\n {SOFTENING}"), ""),
        (format!("{JOHNSON_COOK}\n thermal_exponent = 1.34"), THERMAL),
        (COWPER_SYMONDS.replace("6500 Hz", "0 Hz"), ""),
        (
            COWPER_SYMONDS.replace("rate_exponent = 4", "rate_exponent = 0"),
            "",
        ),
        (COWPER_SYMONDS.replace("6500 Hz", "6500"), ""),
    ] {
        assert!(
            !material(&plastic, thermal).is_valid(),
            "accepted {plastic}"
        );
    }
}
