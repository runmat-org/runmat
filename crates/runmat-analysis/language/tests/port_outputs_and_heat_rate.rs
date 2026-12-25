pub mod support;
use runmat_analysis_core::{
    AuthoredExcitationKind, ExcitationDistribution, FieldLocation, ObservationQuantity,
    ObservationRequest, ObservationTarget, PhysicalSignal, SpatialReduction,
};
use runmat_analysis_language::*;
use support::{source_module, TestHost};

/// A study of a box; `materials` is the text of the `materials.module` it imports every
/// material of.
fn source(materials: &str, model: &str, analysis: &str, outputs: &str) -> String {
    let names = materials
        .lines()
        .filter_map(|line| line.strip_prefix("material ")?.split_whitespace().next())
        .collect::<Vec<_>>();
    let import = if names.is_empty() {
        String::new()
    } else {
        format!(
            "import {{ {} }} from \"./materials.module\"\n",
            names.join(", ")
        )
    };
    format!(
        r#"{import}
geometry part {{
    construct {{
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }}
    region body : solid {{ select result; expect exactly_one }}
    region inlet : face {{ select result; expect one_or_more }}
    region outlet : face {{ select result; expect one_or_more }}
}}
mesh part on geometry.part {{
    tetrahedra {{ order = linear
        target_size = 0.5 m
        maximum_deviation = 0.01 m }}
}}
model physics {{ {model} }}
study response {{
    geometry = geometry.part
    mesh = mesh.part
    model = model.physics
    analysis run {{ {analysis} }}
    {outputs}
}}
"#
    )
}

fn check(materials: &str, model: &str, analysis: &str, outputs: &str) -> CheckedFeaProgram {
    let source = source(materials, model, analysis, outputs);
    FeaCompiler::new(&TestHost::default().with_materials(materials)).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", &source, 1),
        },
    })
}

fn reduction(program: &CheckedFeaProgram) -> runmat_analysis_core::ObservationSpec {
    let step = &program.studies.values().next().unwrap().sequence.steps[0];
    step.observations
        .iter()
        .find_map(|request| match request {
            ObservationRequest::Reduction(spec) => Some(spec.clone()),
            _ => None,
        })
        .expect("reduction observation")
}

// witness: FEA-PUBLIC-LANGUAGE-001/output_expression_forms @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: pressure_drop checks on a fluid analysis and lowers to the mean difference of the
//   finite-volume face pressure over the two named face regions, in from/to order.
#[test]
fn pressure_drop_lowers_to_a_paired_face_pressure_mean_difference() {
    let program = check(
        "",
        "",
        "fluid steady {}",
        "output dp = pressure_drop(analysis.run, from = geometry.part.region.inlet, to = geometry.part.region.outlet)",
    );
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let spec = reduction(&program);
    assert_eq!(spec.quantity, ObservationQuantity::FluidPressure);
    assert_eq!(spec.source_location, FieldLocation::Face);
    assert_eq!(spec.output_location, FieldLocation::Global);
    assert_eq!(spec.spatial_reduction(), SpatialReduction::MeanDifference);
    let ObservationTarget::RegionPair { first, second } = &spec.target else {
        panic!("pressure_drop reads two regions: {:?}", spec.target);
    };
    assert!(first.region_id.contains("inlet") && second.region_id.contains("outlet"));
}

/// A cell field has no values on a face, so the solver would stop after the flow is solved.
#[test]
fn a_cell_field_is_averaged_over_a_body_and_not_over_a_face() {
    let messages = |reduction: &str, quantity: &str, region: &str| {
        check(
            "",
            "",
            "fluid steady {}",
            &format!(
                "output reduced = {reduction}(analysis.run.field.cell.{quantity}, over = \
                 geometry.part.region.{region})"
            ),
        )
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.message.clone())
        .collect::<Vec<_>>()
    };
    for reduction in ["mean", "rms", "integral", "norm"] {
        assert_eq!(
            messages(reduction, "fluid_pressure", "inlet"),
            [format!(
                "`{reduction}` of a cell field over a face isn't available; reduce it over a \
                 body, or use `pressure_drop` for a pressure loss"
            )]
        );
        assert_eq!(
            messages(reduction, "fluid_velocity", "inlet"),
            [format!(
                "`{reduction}` of a cell field over a face isn't available; reduce it over a body"
            )]
        );
        assert!(messages(reduction, "fluid_pressure", "body").is_empty());
    }
    // The largest and smallest value are read in the cells at the face.
    for reduction in ["min", "max"] {
        assert!(messages(reduction, "fluid_pressure", "inlet").is_empty());
    }
}

// witness: FEA-PUBLIC-LANGUAGE-001/output_expression_forms @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: transmission_loss checks on an acoustic harmonic analysis and lowers to the paired
//   dB ratio of the acoustic port intensity, incident region first.
#[test]
fn transmission_loss_lowers_to_the_paired_port_intensity_ratio() {
    let program = check(
        "",
        "",
        "acoustic harmonic { frequencies = [100, 200] Hz }",
        "output tl = transmission_loss(analysis.run, incident = geometry.part.region.inlet, transmitted = geometry.part.region.outlet)",
    );
    assert!(program.is_valid(), "{:#?}", program.diagnostics);
    let spec = reduction(&program);
    assert_eq!(spec.quantity, ObservationQuantity::AcousticPortIntensity);
    assert_eq!(spec.spatial_reduction(), SpatialReduction::TransmissionLoss);
    assert_eq!(
        spec.result_quantity(),
        runmat_analysis_core::ObservationResultQuantity::Physical(
            ObservationQuantity::TransmissionLoss
        )
    );
}

// witness: FEA-PUBLIC-LANGUAGE-001/output_expression_forms @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: port outputs reject solid regions and analyses that do not produce their field.
#[test]
fn port_outputs_reject_solid_regions_and_other_physics() {
    assert!(!check(
        "",
        "",
        "fluid steady {}",
        "output dp = pressure_drop(analysis.run, from = geometry.part.region.body, to = geometry.part.region.outlet)",
    )
    .is_valid());
    assert!(!check(
        "",
        "",
        "acoustic harmonic { frequencies = [100] Hz }",
        "output dp = pressure_drop(analysis.run, from = geometry.part.region.inlet, to = geometry.part.region.outlet)",
    )
    .is_valid());
    assert!(!check(
        "",
        "",
        "fluid steady {}",
        "output tl = transmission_loss(analysis.run, incident = geometry.part.region.inlet, transmitted = geometry.part.region.outlet)",
    )
    .is_valid());
}

// witness: FEA-PUBLIC-LANGUAGE-001/output_expression_forms @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: a heat generation authored in W lowers to a heat-rate signal with resultant-
//   preserving distribution; one in W/m^3 stays a density.
#[test]
fn heat_generation_in_watts_is_a_total_heat_rate() {
    let material = r#"material copper = {
    mass_density = 8960 kg/m^3
    thermal = {
        reference_temperature = 293.15 K
        modulus_temperature_coefficient = 0 K^-1
        conductivity = 400 W/m/K
        specific_heat = 385 J/kg/K
        expansion_coefficient = 0.0000165 K^-1
    }
}"#;
    for (value, distribution, watts) in [
        ("2 W", ExcitationDistribution::PreserveResultant, true),
        (
            "2e6 W/m^3",
            ExcitationDistribution::IntensityPerVolume,
            false,
        ),
    ] {
        let model = format!(
            "thermal {{ reference_temperature = 293.15 K }}\n    assign material.copper to geometry.part.region.body\n    load heater {{ heat_generation on geometry.part.region.body = {value} }}\n    load_case running {{ include load.heater }}"
        );
        let program = check(material, &model, "thermal steady {}", "");
        assert!(program.is_valid(), "{value}: {:#?}", program.diagnostics);
        let model = program
            .models
            .values()
            .find(|model| {
                model
                    .excitations
                    .iter()
                    .any(|excitation| excitation.kind == AuthoredExcitationKind::HeatGeneration)
            })
            .expect("model with a heat generation");
        let excitation = model
            .excitations
            .iter()
            .find(|excitation| excitation.kind == AuthoredExcitationKind::HeatGeneration)
            .expect("heat generation");
        assert_eq!(excitation.distribution, distribution);
        let signal = model
            .signals
            .iter()
            .find(|signal| signal.signal_id() == &excitation.signal_id)
            .expect("signal");
        assert_eq!(
            matches!(signal, PhysicalSignal::HeatRate(_)),
            watts,
            "{value}"
        );
    }
}

// witness: FEA-PUBLIC-LANGUAGE-001/output_expression_forms @
//   shared_infrastructure/mesh_independent/source_check; coverage: partial;
//   boundary: a heat generation with a wrong unit, a target without volume, or both forms in
//   one load is refused at the authored text, and the message says what to write.
#[test]
fn a_heat_generation_that_cannot_apply_says_why_where_it_is_written() {
    let body = "geometry.part.region.body";
    let face = "geometry.part.region.inlet";
    for (load, wanted, at) in [
        (
            format!("heat_generation on {body} = 50 N"),
            vec![
                "power per volume",
                "W/m^3",
                "N measures force",
                "total power in W",
            ],
            "50 N".to_string(),
        ),
        (
            format!("heat_generation on {face} = 50 W"),
            vec!["`heat_generation`", "solid region", "a face region"],
            face.to_string(),
        ),
        (
            format!("heat_generation on {body} = 50 W; heat_generation on {body} = 5000 W/m^3"),
            vec!["applies one action", "lists 2"],
            format!("heat_generation on {body} = 5000 W/m^3"),
        ),
    ] {
        let model = format!(
            "thermal {{ reference_temperature = 293.15 K }}\n    load heater {{ {load} }}\n    load_case running {{ include load.heater }}"
        );
        let program = check("", &model, "thermal steady {}", "");
        let source = source("", &model, "thermal steady {}", "");
        let found = program
            .diagnostics
            .iter()
            .find(|diagnostic| wanted.iter().all(|text| diagnostic.message.contains(text)))
            .unwrap_or_else(|| panic!("{load}: {:#?}", program.diagnostics));
        let span = found.location.as_ref().expect("location").span;
        assert_eq!(source[span.start..span.end].trim(), at);
    }
}
