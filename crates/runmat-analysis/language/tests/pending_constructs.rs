pub mod support;

use runmat_analysis_language::*;
use support::{source_module, TestHost};

/// A study that uses a planned construct fails `check` with that construct's pending id, the
/// same key the capability ledger (docs/simulation/ledger.json) and the Status page carry.
const BASE: &str = r#"
import { steel } from "./materials.module"

geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
    region body : solid { select result; expect exactly_one }
    region skin : face { SELECT; expect one_or_more }
}
model base {
    assign material.steel to geometry.part.region.body
}
model structure {
    BODY
}
"#;

/// The study's `materials.module`; a test adds its own materials after `steel`.
const STEEL: &str = "material steel = {
    mass_density = 7850 kg/m^3
    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
}
";

fn diagnostics(select: &str, body: &str) -> Vec<String> {
    diagnostics_with(select, body, "")
}

/// `extra` holds more materials for the study's `materials.module`.
fn diagnostics_with(select: &str, body: &str, extra: &str) -> Vec<String> {
    let source = BASE.replace("SELECT", select).replace("BODY", body);
    let materials = format!("{STEEL}{extra}\n");
    let host = TestHost::default().with_module("project/materials.module", &materials, 2);
    let program = FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", &source, 1),
        },
    });
    // Parse, binding and semantic diagnostics, as `runmat check` reports them.
    program
        .bound
        .graph
        .diagnostics
        .iter()
        .chain(&program.bound.diagnostics)
        .chain(&program.diagnostics)
        .map(|d| d.message.clone())
        .collect()
}

fn assert_pending(messages: &[String], id: &str) {
    let marker = format!("[pending:{id}]");
    assert!(
        messages.iter().any(|message| message.contains(&marker)),
        "expected {marker} in {messages:#?}"
    );
}

#[test]
fn baseline_checks_clean() {
    let messages = diagnostics("select result", "include model.base");
    assert!(
        !messages.iter().any(|message| message.contains("[pending:")),
        "{messages:#?}"
    );
}

#[test]
fn geometric_predicate_selector_reports_its_pending_id() {
    assert_pending(
        &diagnostics("select normal [0, 0, 1]", "include model.base"),
        "geometry.select.predicate",
    );
}

#[test]
fn parameterized_include_reports_its_pending_id() {
    assert_pending(
        &diagnostics("select result", "include model.base(load = 2 kN)"),
        "language.include.parameterized",
    );
}

#[test]
fn trailing_unit_vector_reports_its_pending_id() {
    let body = "include model.base\n    orientation axes {\n        cartesian {\n            origin = [0, 0, 0] m\n            x_axis = [1, 0, 0]\n            y_axis = [0, 1, 0]\n        }\n    }";
    assert_pending(
        &diagnostics("select result", body),
        "language.vector.trailing-unit",
    );
}

#[test]
fn keyword_declared_name_reports_its_pending_id() {
    let body = "input load : force = 1.5 kN\n    include model.base";
    assert_pending(
        &diagnostics("select result", body),
        "language.keyword-names",
    );
}

#[test]
fn lubrication_constraint_reports_its_pending_id() {
    let body = "include model.base\n    constraint bearing {\n        lubrication.journal { target = geometry.part.region.skin }\n    }";
    assert_pending(&diagnostics("select result", body), "lubrication.family");
}

#[test]
fn total_power_heat_generation_checks_clean() {
    let body = "include model.base\n    load heater {\n        heat_generation on geometry.part.region.body = 2 W\n    }";
    let messages = diagnostics("select result", body);
    assert!(
        !messages
            .iter()
            .any(|message| message.contains("heat generation")),
        "{messages:#?}"
    );
}

/// The siemens is a unit (G79): conductivity written `S/m` checks exactly as `A/V/m` does, and
/// both name the same unit.
#[test]
fn siemens_per_metre_checks_and_equals_ampere_per_volt_metre() {
    let copper = |conductivity: &str| {
        format!(
            "material copper = {{\n    mass_density = 8960 kg/m^3\n    elastic = {{ youngs_modulus = 117 GPa, poisson_ratio = 0.34 }}\n    electrical = {{ reference_temperature = 293.15 K, conductivity = {conductivity}, resistive_heating_coefficient = 0.0039 K^-1, relative_permittivity = 1, relative_permeability = 1 }}\n}}"
        )
    };
    let siemens = diagnostics_with("select result", "include model.base", &copper("5.8e7 S/m"));
    let ampere = diagnostics_with(
        "select result",
        "include model.base",
        &copper("5.8e7 A/V/m"),
    );
    assert!(
        !siemens
            .iter()
            .any(|message| message.contains("unit") || message.contains("[pending:")),
        "{siemens:#?}"
    );
    assert_eq!(siemens, ampere);
    assert_eq!(
        runmat_types::physical::parse_unit_expression("S/m").unwrap(),
        runmat_types::physical::parse_unit_expression("A/V/m").unwrap()
    );
}

/// A plastic law is a word, as fluid and porous laws are (it was a string before 0.7.4).
#[test]
fn bare_plastic_law_identifier_checks_clean() {
    let extra = "material soft = {\n    mass_density = 7850 kg/m^3\n    elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }\n    plastic = { law = j2_isotropic_linear_hardening, yield_stress = 250 MPa, isotropic_hardening_modulus = 1 GPa }\n}";
    let messages = diagnostics_with("select result", "include model.base", extra);
    assert!(
        !messages
            .iter()
            .any(|message| message.contains("law") || message.contains("plastic")),
        "{messages:#?}"
    );
}

/// An input whose value has the wrong quantity names both quantities as the author writes them.
#[test]
fn input_value_type_mismatch_names_quantities_not_rust_types() {
    let body = "input rise : temperature_difference = 20 degC\n    include model.base";
    let messages = diagnostics("select result", body);
    let message = messages
        .iter()
        .find(|message| message.contains("input `rise`") || message.contains("input value"))
        .unwrap_or_else(|| panic!("{messages:#?}"));
    assert!(message.contains("temperature difference"), "{message}");
    for leaked in ["DynamicDimension", "PhysicalDimension", "Quantity("] {
        assert!(!message.contains(leaked), "{message}");
    }
}
