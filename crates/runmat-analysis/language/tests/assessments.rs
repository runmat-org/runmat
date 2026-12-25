mod support;
use runmat_analysis_language::*;
use support::{source_module, TestHost};
const BASE: &str = r#"
geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
    region body : solid { select result; expect exactly_one }
}
mesh part on geometry.part {
    tetrahedra { order = linear; target_size = 0.1 m; maximum_deviation = 0.01 m }
}
model structure {}
study response {
    geometry = geometry.part
    mesh = mesh.part
    model = model.structure
    analysis response { structural transient { start_time = 0 s; end_time = 0.1 s; time_step = 0.001 s } }
    output spatial_peak = max(magnitude(analysis.response.field.node.displacement), over = geometry.part.region.body)
    output history = sample(output.spatial_peak, over = time, at = [0 s, 0.05 s, 0.1 s])
    output peak = max(output.history, over = time)
    assessment deflection {
        value = output.peak
        maximum = 1 mm
        evidence = authored_samples
    }
}
"#;
fn check(source: &str) -> CheckedFeaProgram {
    let host = TestHost::default()
        .with_module("project/unused.fea", "", 2)
        .with_geometry("project/unused.step", 3)
        .with_function("project/unused.m", "unused", Vec::new(), Vec::new());
    FeaCompiler::new(&host).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    })
}
#[test]
fn threshold_is_typed_and_retained() {
    use runmat_analysis_core::AssessmentEvidenceRequirement;
    for bound in [FeaContextualWord::Minimum, FeaContextualWord::Maximum] {
        for evidence in [
            AssessmentEvidenceRequirement::AuthoredSamples,
            AssessmentEvidenceRequirement::CertifiedBound,
        ] {
            let source = BASE
                .replace("maximum = 1 mm", &format!("{} = 1 mm", bound.as_source()))
                .replace(
                    "authored_samples",
                    FeaContextualWord::EvidenceValue(evidence).as_source(),
                );
            let checked = check(&source);
            assert!(
                !checked
                    .diagnostics
                    .iter()
                    .any(|d| d.severity == FeaDiagnosticSeverity::Error),
                "{:?}",
                checked.diagnostics
            );
            let study = checked.studies.values().next().unwrap();
            assert_eq!(study.assessments.len(), 1);
            assert_eq!(study.assessments[0].evidence, evidence);
            let (minimum, maximum) = study.assessments[0].rule.bounds();
            let retained = match bound {
                FeaContextualWord::Minimum => minimum,
                FeaContextualWord::Maximum => maximum,
                _ => unreachable!("the matrix contains only assessment bound properties"),
            };
            assert_eq!(retained.unwrap().canonical_value(), 0.001);
        }
    }
}
#[test]
fn wrong_units_and_duplicate_settings_are_rejected() {
    for source in [
        BASE.replace("1 mm", "1 N"),
        BASE.replace("maximum = 1 mm", "maximum = 1 mm\n maximum = 2 mm"),
    ] {
        assert!(check(&source)
            .diagnostics
            .iter()
            .any(|d| d.severity == FeaDiagnosticSeverity::Error));
    }
}

/// The verdict judges a point of a transient at every computed time, so a limit on the plain
/// output is as valid as one on written samples.
#[test]
fn a_limit_on_a_point_of_a_transient_needs_no_samples() {
    let point =
        "interpolate(magnitude(analysis.response.field.node.displacement), at = [1, 0.5, 0.5] m)";
    let sampled = BASE.replace(
        "max(magnitude(analysis.response.field.node.displacement), over = geometry.part.region.body)",
        point,
    );
    assert_ne!(sampled, BASE);
    let plain = sampled.replace("value = output.peak", "value = output.spatial_peak");
    assert_ne!(plain, sampled);
    for source in [sampled, plain] {
        let checked = check(&source);
        assert!(checked.is_valid(), "{:?}", checked.diagnostics);
    }
}

fn errors(source: &str) -> Vec<(String, String)> {
    check(source)
        .diagnostics
        .into_iter()
        .filter(|d| d.severity == FeaDiagnosticSeverity::Error)
        .map(|d| (d.code.to_string(), d.message))
        .collect()
}

fn shell_display(unit: &str) -> String {
    BASE.replace(
        "    assessment deflection",
        &format!(
            "    output skin = analysis.response.field.element.shell_von_mises\n    \
             display skin {{ unit = \"{unit}\" }}\n    assessment deflection"
        ),
    )
}

/// The von Mises stress on a shell's surface is a stress: it is shown in MPa, and a force per
/// length is refused by name.
#[test]
fn a_shell_von_mises_stress_is_shown_in_a_stress_unit() {
    assert_eq!(errors(&shell_display("MPa")), []);
    assert_eq!(
        errors(&shell_display("kN/m")),
        [(
            "fea.semantic.display_unit".to_string(),
            "display unit `kN/m` does not measure this field's quantity; use a stress or pressure \
             unit such as `MPa`"
                .to_string()
        )]
    );
}

/// The solver has no rule that weights the results of beam and shell elements, and an extremum of a
/// signed one could hide a larger value of the other sign. The refusal is on the reduced output
/// alone and comes before any meshing. The von Mises stress of a shell has a largest value.
#[test]
fn a_reduction_over_a_beam_or_shell_is_refused_where_it_is_written() {
    for row in runmat_analysis_core::SOURCE_QUANTITIES {
        let element = match row.name.split_once('_') {
            Some((element @ ("beam" | "shell"), _)) => element,
            _ => continue,
        };
        for reduction in [
            "min",
            "max",
            "mean",
            "rms",
            "norm",
            "integral",
            "resultant",
            "moment",
        ] {
            let about = if reduction == "moment" {
                "about = [0, 0, 0] m, "
            } else {
                ""
            };
            let source = BASE.replace(
                "    assessment deflection",
                &format!(
                    "    output raw = analysis.response.field.element.{name}\n    \
                     output reduced = {reduction}(analysis.response.field.element.{name}, \
                     {about}over = geometry.part.region.body)\n    assessment deflection",
                    name = row.name
                ),
            );
            let found = errors(&source);
            if matches!(row.name, "shell_von_mises" | "beam_normal_stress")
                && matches!(reduction, "min" | "max")
            {
                assert_eq!(found, [], "{reduction}");
                continue;
            }
            let refusal = format!(
                "`{reduction}` over a {element} isn't available yet; output the field `{}` itself \
                 to see its values",
                row.name
            );
            assert_eq!(
                found
                    .iter()
                    .filter(|(code, _)| code == "fea.semantic.output_operation")
                    .map(|(_, message)| message.as_str())
                    .collect::<Vec<_>>(),
                [refusal.as_str()],
                "{found:?}"
            );
        }
        let whole = BASE.replace(
            "    assessment deflection",
            &format!(
                "    output raw = analysis.response.field.element.{}\n    assessment deflection",
                row.name
            ),
        );
        assert_eq!(errors(&whole), [], "{}", row.name);
    }
}

/// `BASE` with a face, an edge, the output `reduced` and `rule` for the assessment that reads it.
fn reduced_study(output: &str, rule: &str) -> String {
    BASE.replace(
        "    region body : solid { select result; expect exactly_one }",
        "    region body : solid { select result; expect exactly_one }\n    \
         region side : face { select result; expect one_or_more }\n    \
         region rim : edge { select result; expect one_or_more }",
    )
    .replace(
        "    assessment deflection",
        &format!("    {output}\n    assessment deflection"),
    )
    .replace("value = output.peak", "value = output.reduced")
    .replace("maximum = 1 mm", rule)
}

const DISPLACEMENT: &str = "magnitude(analysis.response.field.node.displacement)";

/// `norm` is the square root of an integral, so it is in m^2.5 over a body and in m^2 over a face
/// for a displacement in m. A limit in another unit is refused where it is written.
#[test]
fn a_limit_on_a_norm_has_the_unit_of_the_norm() {
    let norm = |region: &str, limit: &str| {
        errors(&reduced_study(
            &format!("output reduced = norm({DISPLACEMENT}, over = geometry.part.region.{region})"),
            &format!("maximum = {limit}"),
        ))
    };
    let advice = "`norm` adds up over the region, so its value grows with the region's size. Use \
                  `rms` for a typical value, or `max` for the largest. If an earlier version \
                  reported passed or failed for this limit, that verdict doesn't mean anything";
    for (limit, named) in [
        ("1 mm", "in m (length)"),
        ("1 m^2", "in m^2 (area)"),
        ("1 m^3", "in m^3 (volume)"),
        ("1", "without a unit"),
    ] {
        assert_eq!(
            norm("body", limit),
            [(
                "fea.semantic.procedure".to_string(),
                format!(
                    "assessment `deflection`: output `reduced` is in m^2.5, so it can't be \
                     compared with a limit {named}. {advice}"
                )
            )]
        );
    }
    assert_eq!(norm("side", "1 m^2"), []);
    let refused = norm("side", "1 mm");
    assert!(
        refused[0]
            .1
            .contains("output `reduced` is in m^2, so it can't be compared with a limit in m"),
        "{refused:?}"
    );
    let program = check(&reduced_study(
        &format!("output reduced = norm({DISPLACEMENT}, over = geometry.part.region.body)"),
        "maximum = 1 mm",
    ));
    let refusal = program
        .diagnostics
        .iter()
        .find(|d| d.message.contains("m^2.5"))
        .unwrap();
    let source = reduced_study(
        &format!("output reduced = norm({DISPLACEMENT}, over = geometry.part.region.body)"),
        "maximum = 1 mm",
    );
    let start = refusal.location.as_ref().unwrap().span.start;
    assert!(source[start..].starts_with("assessment deflection"));
}

/// The peak of a norm over time keeps the unit of the norm.
#[test]
fn a_reduction_of_a_norm_over_time_keeps_its_unit() {
    let series = |reduction: &str| {
        errors(&reduced_study(
            &format!(
                "output sum = norm({DISPLACEMENT}, over = geometry.part.region.body)\n    \
                 output sums = sample(output.sum, over = time, at = [0 s, 0.05 s, 0.1 s])\n    \
                 output reduced = {reduction}(output.sums, over = time)"
            ),
            "maximum = 1 mm",
        ))
    };
    for reduction in ["max", "min", "absmax"] {
        let refused = series(reduction);
        assert_eq!(refused.len(), 1, "{reduction}: {refused:?}");
        assert!(refused[0].1.contains("is in m^2.5"), "{refused:?}");
    }
}

#[test]
fn a_limit_on_an_integral_names_the_unit_of_the_integral() {
    let integral = |limit: &str| {
        errors(&reduced_study(
            &format!("output reduced = integral({DISPLACEMENT}, over = geometry.part.region.body)"),
            &format!("maximum = {limit}"),
        ))
    };
    assert_eq!(integral("1 m^4"), []);
    let refused = integral("1 mm");
    assert_eq!(
        refused.iter().map(|(_, m)| m.as_str()).collect::<Vec<_>>(),
        [
            "assessment `deflection`: output `reduced` is in m^4, so it can't be compared with a \
          limit in m (length). `integral` adds up over the region and isn't an average. Use \
          `mean` for the average"
        ]
    );
}

/// The solver has no integration rule for an edge and would stop only after meshing. `min` and
/// `max` need none.
#[test]
fn a_weighted_reduction_over_an_edge_or_vertex_is_refused_where_it_is_written() {
    let found = |reduction: &str, role: &str| {
        let about = if reduction == "moment" {
            "about = [0, 0, 0] m, "
        } else {
            ""
        };
        let field = if matches!(reduction, "min" | "max") {
            DISPLACEMENT
        } else {
            "analysis.response.field.node.displacement"
        };
        errors(
            &BASE
                .replace(
                    "    region body : solid { select result; expect exactly_one }",
                    &format!(
                        "    region body : solid {{ select result; expect exactly_one }}\n    \
                         region rim : {role} {{ select result; expect one_or_more }}"
                    ),
                )
                .replace(
                    "    assessment deflection",
                    &format!(
                        "    output reduced = {reduction}({field}, {about}over = \
                         geometry.part.region.rim)\n    assessment deflection"
                    ),
                ),
        )
    };
    for (role, place, reductions) in [
        (
            "edge",
            "an edge",
            &["norm", "rms", "mean", "integral", "resultant", "moment"][..],
        ),
        ("vertex", "a vertex", &["norm", "rms", "mean"][..]),
    ] {
        for reduction in reductions {
            let refusal = format!(
                "`{reduction}` over {place} isn't available; reduce the field over a face or a \
                 body, or read it at points with `interpolate`"
            );
            let messages = found(reduction, role);
            assert!(
                messages.contains(&("fea.semantic.output_operation".to_string(), refusal)),
                "{messages:?}"
            );
        }
        for reduction in ["min", "max"] {
            assert_eq!(found(reduction, role), [], "{reduction} over {place}");
        }
    }
}

#[test]
fn imported_assessment_requires_a_complete_logical_record() {
    use runmat_types::{OperationParameter, OperationParameterArity, OperationTypePattern};
    use std::collections::BTreeMap;
    let source = format!(
        "import {{ verify }} from \"./verify.m\"\n{}",
        BASE.replace("maximum = 1 mm", "function = verify\n parameters = [1 mm]")
    );
    let complete = OperationTypePattern::Record(BTreeMap::from([
        ("evaluated".into(), OperationTypePattern::LogicalScalar),
        ("accepted".into(), OperationTypePattern::LogicalScalar),
    ]));
    for (output, valid) in [
        (complete, true),
        (OperationTypePattern::Any, false),
        (OperationTypePattern::LogicalScalar, false),
    ] {
        let host = TestHost::default().with_function(
            "project/verify.m",
            "verify",
            vec![
                OperationParameter {
                    name: "value".into(),
                    value: OperationTypePattern::NumericScalar,
                    arity: OperationParameterArity::Required,
                    default: None,
                },
                OperationParameter {
                    name: "limit".into(),
                    value: OperationTypePattern::NumericScalar,
                    arity: OperationParameterArity::Required,
                    default: None,
                },
            ],
            vec![output],
        );
        let checked = FeaCompiler::new(&host).check(CheckRequest {
            modules: ModuleGraphRequest {
                source_root: LogicalSourcePath::new("project").unwrap(),
                root: source_module("project/main.fea", &source, 1),
            },
        });
        assert_eq!(checked.is_valid(), valid, "{:#?}", checked.diagnostics);
        // A function decides itself what the number of a norm over a body means.
        let norm = source.replace("= max(magnitude", "= norm(magnitude");
        assert_ne!(norm, source);
        let of_norm = FeaCompiler::new(&host).check(CheckRequest {
            modules: ModuleGraphRequest {
                source_root: LogicalSourcePath::new("project").unwrap(),
                root: source_module("project/main.fea", &norm, 1),
            },
        });
        assert_eq!(of_norm.is_valid(), valid, "{:#?}", of_norm.diagnostics);
        if valid {
            let definition = &checked.studies.values().next().unwrap().assessments[0];
            let runmat_analysis_core::AssessmentRule::Function {
                function,
                parameters,
            } = &definition.rule
            else {
                panic!("wrong assessment rule")
            };
            assert_eq!(function.module_path, "project/verify.m");
            assert_eq!(function.source_digest, [9; 32]);
            assert_eq!(parameters[0].canonical_value(), 0.001);
        }
    }
}
