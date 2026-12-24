pub mod support;
use runmat_analysis_core::{
    ExcitationCaseId, ExcitationCaseSelection, ProcedureStep, StepObjectRef,
};
use runmat_analysis_language::*;
use support::{source_module, TestHost};

const SOURCE: &str = r#"
geometry part {
    construct {
        feature body = box(width = 1 m, depth = 1 m, height = 1 m)
        result = feature.body
    }
    region pad : face {
        select result
        expect one_or_more
    }
}
mesh volume on geometry.part {
    tetrahedra {
        order = linear
        target_size = 0.5 m
        maximum_deviation = 0.01 m
    }
}
model loaded {
    constraint support { structural.fixed { target = geometry.part.region.pad } }
    load probe { force on geometry.part.region.pad = [0, 1, 0] N }
    load_case service { include load.probe }
    load_case proof { include load.probe }
}
study selected {
    geometry = geometry.part
    mesh = mesh.volume
    model = model.loaded
    analysis implicit { structural static {} }
    analysis unloaded { structural static { load_cases = [] } }
    analysis loaded { structural static { load_cases = [load_case.service] } }
}
"#;

fn check(source: &str) -> CheckedFeaProgram {
    FeaCompiler::new(&TestHost::default()).check(CheckRequest {
        modules: ModuleGraphRequest {
            source_root: LogicalSourcePath::new("project").unwrap(),
            root: source_module("project/main.fea", source, 1),
        },
    })
}

#[test]
fn load_case_selection_survives_realization_without_disabling_supports() {
    let checked = check(SOURCE);
    assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
    let resolved = checked
        .resolve_study("project/main.fea", "selected")
        .unwrap();
    let realized = resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .unwrap();
    let steps = &realized.sequence.steps;
    assert_eq!(
        steps[0].excitation_case_selection,
        ExcitationCaseSelection::All
    );
    assert_eq!(
        steps[1].excitation_case_selection,
        ExcitationCaseSelection::Only(vec![])
    );
    assert_eq!(
        steps[2].excitation_case_selection,
        ExcitationCaseSelection::Only(vec![ExcitationCaseId("load_case.service".into())])
    );
    assert_eq!(realized.model.constraints.len(), 1);
    for step in steps {
        assert!(step.object_is_active(&StepObjectRef::Constraint(
            realized.model.constraints[0].constraint_id.clone()
        )));
    }
}

#[test]
fn load_case_selection_rejects_invalid_or_ambiguous_lists() {
    for replacement in [
        "load_cases = [load_case.absent]",
        "load_cases = [load_case.service, load_case.service]",
        "load_cases = [load.probe]",
        "load_cases = [1]",
        "load_cases = 1",
        "load_cases <= []",
        "load_cases.nested = []",
        "load_cases = []\nload_cases = [load_case.service]",
    ] {
        let checked = check(&SOURCE.replace("load_cases = [load_case.service]", replacement));
        assert!(!checked.is_valid(), "accepted {replacement}");
    }
}

/// `SOURCE` with the last analysis replaced by `analysis`.
fn with_loaded_step(analysis: &str) -> String {
    let step = "analysis loaded { structural static { load_cases = [load_case.service] } }";
    assert!(SOURCE.contains(step));
    SOURCE.replace(step, analysis)
}

#[test]
fn load_cases_beside_the_procedure_select_the_same_loads_as_inside_it() {
    let checked = check(&with_loaded_step(
        "analysis loaded {\n        structural static {}\n        load_cases = [load_case.service]\n    }",
    ));
    assert!(checked.is_valid(), "{:#?}", checked.diagnostics);
    let resolved = checked
        .resolve_study("project/main.fea", "selected")
        .unwrap();
    let realized = resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .unwrap();
    assert_eq!(
        realized.sequence.steps[2].excitation_case_selection,
        ExcitationCaseSelection::Only(vec![ExcitationCaseId("load_case.service".into())])
    );
}

#[test]
fn a_step_refuses_a_repeated_selection_and_an_unknown_name_in_either_place() {
    for (analysis, message) in [
        (
            "analysis loaded {\n structural static { load_cases = [load_case.service] }\n load_cases = [load_case.service]\n }",
            "`load_cases` is set more than once for this step",
        ),
        (
            "analysis loaded {\n structural static {}\n load_cases = [load_case.absent]\n }",
            "load case `load_case.absent` must resolve uniquely in the study model",
        ),
        (
            "analysis loaded {\n structural static { load_cases = [load_case.absent] }\n }",
            "load case `load_case.absent` must resolve uniquely in the study model",
        ),
        (
            "analysis loaded {\n structural static {}\n initial_conditions = [model.initial.absent]\n }",
            "model has no initial condition `absent`",
        ),
    ] {
        let checked = check(&with_loaded_step(analysis));
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains(message)),
            "{analysis}: {:#?}",
            checked.diagnostics
        );
    }
}

#[test]
fn a_name_no_rule_reads_is_refused_beside_inside_and_in_the_model() {
    for (analysis, message) in [
        (
            "analysis loaded {\n structural static {}\n banana = 3\n }",
            "`banana` is not a member of an analysis step",
        ),
        (
            "analysis loaded {\n structural static {}\n load_case = [load_case.service]\n }",
            "`load_case` is not a member of an analysis step; did you mean `load_cases`?",
        ),
        (
            "analysis loaded {\n structural static {}\n banana { size = 3 }\n }",
            "`banana` is not a member of an analysis step",
        ),
        (
            "analysis loaded {\n structural static { banana { size = 3 } }\n }",
            "`banana` is not a member of `structural static`",
        ),
        (
            "analysis loaded {\n structural static { retain kept }\n }",
            "`retain` belongs beside the `structural static` block, not inside its braces",
        ),
        (
            "analysis loaded {\n structural static { accuracy { algebraic_relative_tolerance = 0.001 } }\n }",
            "`accuracy` belongs beside the `structural static` block, not inside its braces",
        ),
    ] {
        let checked = check(&with_loaded_step(analysis));
        assert!(
            checked
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.message.contains(message)),
            "{analysis}: {:#?}",
            checked.diagnostics
        );
    }
    let model = SOURCE.replace("model loaded {", "model loaded {\n    banana = 3");
    assert!(
        check(&model)
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message == "`banana` is not a member of a model"),
        "{:#?}",
        check(&model).diagnostics
    );
    // An input written with a block is a member like any other.
    let model = SOURCE.replace(
        "model loaded {",
        "model loaded {\n    input film : heat_transfer_coefficient { default = 35 W/m^2/K }",
    );
    assert!(
        check(&model).diagnostics.is_empty(),
        "{:#?}",
        check(&model).diagnostics
    );
}

const DISPLACED: &str = "initial displaced { structural.displacement { target = whole_model; uniform = [0 m, 0.001 m, 0 m]; frame = global } }";

/// The third step of `SOURCE` written as `analysis`, in a model that declares a start displacement.
fn step_with_a_declared_start(analysis: &str) -> Result<ProcedureStep, Vec<FeaDiagnostic>> {
    let source = with_loaded_step(analysis).replace(
        "load_case service {",
        &format!("{DISPLACED}\n    load_case service {{"),
    );
    let checked = check(&source);
    if !checked.is_valid() {
        return Err(checked.diagnostics);
    }
    let resolved = checked
        .resolve_study("project/main.fea", "selected")
        .unwrap();
    let realized = resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .unwrap();
    Ok(realized.sequence.steps[2].clone())
}

#[test]
fn a_step_that_has_no_start_compiles_the_same_with_and_without_initial_conditions() {
    let line = "initial_conditions = [model.initial.displaced]";
    for procedure in [
        "structural static { HERE }",
        "structural modal { modes = 1\n HERE }",
        "structural harmonic { frequencies = [10] Hz\n HERE }",
        "thermomechanical steady { HERE }",
    ] {
        let step = |inside: &str, beside: &str| {
            step_with_a_declared_start(&format!(
                "analysis loaded {{\n {}\n {beside}\n }}",
                procedure.replace("HERE", inside)
            ))
            .unwrap_or_else(|diagnostics| panic!("{procedure}: {diagnostics:#?}"))
        };
        let plain = step("", "");
        assert_eq!(step(line, ""), plain, "{procedure}");
        assert_eq!(step("", line), plain, "{procedure}");
    }
}

#[test]
fn a_nonlinear_step_refuses_a_selected_start_and_names_the_line() {
    for family in ["structural", "thermomechanical"] {
        let domain = "start_load_factor = 0\n end_load_factor = 1";
        let line = "initial_conditions = [model.initial.displaced]";
        for analysis in [
            format!("analysis loaded {{\n {family} nonlinear {{ {domain}\n {line} }}\n }}"),
            format!("analysis loaded {{\n {family} nonlinear {{ {domain} }}\n {line}\n }}"),
        ] {
            let diagnostics = step_with_a_declared_start(&analysis).unwrap_err();
            assert!(
                diagnostics
                    .iter()
                    .any(|diagnostic| diagnostic.message.contains(&format!(
                        "analysis `loaded`: `{family} nonlinear` starts unloaded and undeformed"
                    )) && diagnostic
                        .message
                        .contains("remove `initial_conditions`")),
                "{analysis}: {diagnostics:#?}"
            );
        }
    }
}
