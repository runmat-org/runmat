//! Static run admission reported at check time.
//!
//! Every rule a run would apply before meshing (family x procedure registry, procedure graph,
//! constraint and initial-condition kinds, the conjugate heat initial temperature, the
//! fluid–structure interface, observation binding against the family's declared fields,
//! strict accelerator placement, and the fluid–solid face rule on the imported CAD's shared
//! faces) runs here
//! through the same `runmat_analysis_fea::admission` functions native preparation calls, so
//! `runmat check` and `runmat run` report the same diagnostic id.
//!
//! A study that runs, but whose beam section numbers don't determine a stress it asks for, gets
//! the warning that its published result carries.

use super::beam_and_shell_regions::{outputs_without_elements, Regions};
use runmat_analysis_core::{AuthoredStudyInputBinding, RealizedStudy};
use runmat_analysis_fea::admission::{
    admit_accelerator_policy, admit_study, load_time_notices, load_warnings,
    structural_chain_refusal, unused_input_warnings, AdmissionIssue, InputKind, UnusedInput,
};
use runmat_analysis_fea::diagnostics::{
    FeaDiagnostic as RunDiagnostic, FeaDiagnosticSeverity as RunSeverity,
};
use runmat_analysis_fea::properties::undetermined_beam_stresses_of_study;
use runmat_analysis_language::{
    CheckedFeaProgram, CheckedFeaStatement, CheckedFeaStatementKind, FeaDiagnostic,
    FeaDiagnosticLocation, FeaDiagnosticPhase, FeaDiagnosticSeverity, FeaModelDefinitionKind,
    FeaRelatedDiagnostic, FeaSymbolKey, FeaSymbolKind, GeometryInspection, LogicalSourcePath,
    ResolvedAnalysisStudy,
};

/// Sweep cases admitted per sweep. Admission depends on the authored shape, which inputs rarely
/// change; the bound keeps checking large sweeps cheap.
const MAXIMUM_ADMITTED_SWEEP_CASES: usize = 64;

pub(super) fn append_admission_diagnostics(
    program: &mut CheckedFeaProgram,
    root: &LogicalSourcePath,
) {
    if program
        .bound
        .graph
        .diagnostics
        .iter()
        .chain(&program.bound.diagnostics)
        .chain(&program.diagnostics)
        .any(|diagnostic| diagnostic.severity == FeaDiagnosticSeverity::Error)
    {
        return;
    }
    let module = root.as_str();
    let mut diagnostics = Vec::new();
    let studies = program
        .studies
        .values()
        .filter(|study| study.module_path == module)
        .map(|study| study.study_id.clone())
        .collect::<Vec<_>>();
    for id in studies {
        let Ok(resolved) = program.resolve_study(module, &id) else {
            continue;
        };
        let inspection = inspection_of(program, &resolved);
        let (issues, warnings) = admit_resolved(&resolved, inspection, &[Vec::new()]);
        let admitted = issues.is_empty();
        push(
            program,
            root,
            FeaSymbolKind::Study,
            &id,
            issues,
            warnings,
            &mut diagnostics,
        );
        let notices = if admitted {
            load_notices(program, &resolved, &[Vec::new()])
        } else {
            Vec::new()
        };
        push_notices(
            program,
            root,
            FeaSymbolKind::Study,
            &id,
            notices,
            &mut diagnostics,
        );
    }
    let sweeps = program
        .sweeps
        .values()
        .filter(|sweep| sweep.module_path == module)
        .map(|sweep| sweep.sweep_id.clone())
        .collect::<Vec<_>>();
    for id in sweeps {
        let Ok(resolved) = program.resolve_sweep(module, &id) else {
            continue;
        };
        let Ok(cases) = resolved.sweep.expand_cases(&resolved.study.study) else {
            continue;
        };
        let inputs = cases
            .into_iter()
            .take(MAXIMUM_ADMITTED_SWEEP_CASES)
            .map(|case| {
                case.bindings
                    .into_iter()
                    .map(|binding| AuthoredStudyInputBinding {
                        input_id: binding.input_id,
                        value: binding.value,
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let inspection = inspection_of(program, &resolved.study);
        let (issues, warnings) = admit_resolved(&resolved.study, inspection, &inputs);
        let admitted = issues.is_empty();
        push(
            program,
            root,
            FeaSymbolKind::Sweep,
            &id,
            issues,
            warnings,
            &mut diagnostics,
        );
        let notices = if admitted {
            load_notices(program, &resolved.study, &inputs)
        } else {
            Vec::new()
        };
        push_notices(
            program,
            root,
            FeaSymbolKind::Sweep,
            &id,
            notices,
            &mut diagnostics,
        );
    }
    program.diagnostics.extend(diagnostics);
}

/// The check-time inspection of the study's imported geometry, when it has one.
fn inspection_of<'a>(
    program: &'a CheckedFeaProgram,
    resolved: &ResolvedAnalysisStudy,
) -> Option<&'a GeometryInspection> {
    program
        .geometry_inspections
        .iter()
        .find(|((module, geometry), _)| {
            module.as_str() == resolved.geometry.module_path
                && *geometry == resolved.geometry.geometry_id
        })
        .map(|(_, inspection)| &inspection.facts)
}

/// The analysis a refusal is about, when it is about one: a study whose analyses can't run
/// together is refused at the analysis that doesn't fit.
fn refused_analysis<'a>(
    program: &'a CheckedFeaProgram,
    root: &LogicalSourcePath,
    study: &str,
    issue: &AdmissionIssue,
) -> Option<&'a CheckedFeaStatement> {
    let sequence = &program
        .studies
        .values()
        .find(|checked| checked.module_path == root.as_str() && checked.study_id == study)?
        .sequence;
    let (step, refusal) = structural_chain_refusal(sequence)?;
    if refusal != *issue {
        return None;
    }
    let declaration = program.declarations.get(&(
        root.clone(),
        FeaSymbolKey {
            kind: FeaSymbolKind::Study,
            name: study.to_string(),
        },
    ))?;
    declaration
        .statements
        .iter()
        .find(|statement| match &statement.kind {
            CheckedFeaStatementKind::Block { header, .. } => {
                let mut words = header.split_whitespace();
                words.next() == Some("analysis") && words.next() == Some(step.as_str())
            }
            _ => false,
        })
}

/// A warning about a study that runs, with the inputs it is about when it names some.
#[derive(PartialEq)]
struct AdmissionWarning {
    diagnostic: RunDiagnostic,
    inputs: Vec<UnusedInput>,
}

/// Admission issues and warnings over each input set the root realizes, deduplicated. A study
/// whose inputs cannot be realized without a sweep case is left to run time.
fn admit_resolved(
    resolved: &ResolvedAnalysisStudy,
    inspection: Option<&GeometryInspection>,
    input_sets: &[Vec<AuthoredStudyInputBinding>],
) -> (Vec<AdmissionIssue>, Vec<AdmissionWarning>) {
    let regions = Regions {
        definitions: &resolved.geometry.regions,
        inspection,
    };
    let mut issues = Vec::new();
    let mut warnings = Vec::new();
    for inputs in input_sets {
        let Ok(realized) =
            resolved
                .study
                .realize_with_models(&resolved.models, &resolved.geometry, inputs)
        else {
            continue;
        };
        let may_share =
            |first: &str, second: &str| regions.share_an_entity(first, second) != Some(false);
        for warning in undetermined_beam_stresses_of_study(&realized, &may_share) {
            let warning = AdmissionWarning {
                diagnostic: warning,
                inputs: Vec::new(),
            };
            if !warnings.contains(&warning) {
                warnings.push(warning);
            }
        }
        let found = match admit_study(&realized, &resolved.material_catalog) {
            Ok(_) => admit_accelerator_policy(
                &realized.sequence.steps,
                resolved.execution_policy.as_ref(),
            )
            .err()
            .into_iter()
            .collect(),
            Err(found) => found,
        };
        let unused = unused_input_warnings(&realized)
            .into_iter()
            .map(|warning| (warning.issue, warning.inputs));
        let loads = load_warnings(&realized)
            .into_iter()
            .map(|issue| (issue, Vec::new()));
        for (issue, inputs) in unused.chain(loads) {
            let diagnostic = RunDiagnostic {
                code: issue.code.into(),
                severity: RunSeverity::Warning,
                message: issue.display_message(),
            };
            let warning = AdmissionWarning { diagnostic, inputs };
            if !warnings.contains(&warning) {
                warnings.push(warning);
            }
        }
        let faces =
            super::fluid_solid_faces::fluid_solid_face_issues(resolved, &realized, inspection);
        let without_elements = outputs_without_elements(&realized, &regions);
        for issue in found.into_iter().chain(faces).chain(without_elements) {
            if !issues.contains(&issue) {
                issues.push(issue);
            }
        }
    }
    (issues, warnings)
}

/// A message about a whole study or sweep, which names it. The result of a study writes the
/// warnings of its run the same way, so that a warning both of them give is the same text.
pub(in crate::analysis) fn root_message(
    noun: &str,
    id: &str,
    message: impl std::fmt::Display,
) -> String {
    format!("{noun} `{id}`: {message}")
}

/// The statement of the model that declares `input`.
fn declaration_of(
    program: &CheckedFeaProgram,
    input: &UnusedInput,
) -> Option<FeaDiagnosticLocation> {
    let declared = match input.kind {
        InputKind::Constraint => FeaModelDefinitionKind::Constraint,
        InputKind::Boundary => FeaModelDefinitionKind::Load,
    };
    program
        .declarations
        .iter()
        .filter(|((module, key), _)| {
            module.as_str() == input.module_path
                && key.kind == FeaSymbolKind::Model
                && key.name == input.model_id
        })
        .flat_map(|((module, _), model)| {
            model
                .statements
                .iter()
                .map(move |statement| (module, statement))
        })
        .find(|(_, statement)| {
            matches!(&statement.kind, CheckedFeaStatementKind::ModelDefinition { kind, name, .. }
                if *kind == declared && *name == input.name)
        })
        .map(|(module, statement)| FeaDiagnosticLocation {
            path: module.clone(),
            span: statement.span,
        })
}

/// What the time steps of `realized` make of its loads, with values in the units `program` writes
/// them in, or else in SI units. The check, the start of a run and the saved result all say this.
pub fn load_time_diagnostics(
    program: Option<&CheckedFeaProgram>,
    realized: &RealizedStudy,
) -> Vec<RunDiagnostic> {
    load_time_notices(realized)
        .into_iter()
        .map(|notice| RunDiagnostic {
            code: notice.code().into(),
            severity: RunSeverity::Warning,
            message: notice.message(|dimension| {
                program.and_then(|program| program.study_unit(realized, dimension))
            }),
        })
        .collect()
}

/// The [`load_time_diagnostics`] of a study with each of `input_sets`, each text once.
fn load_notices(
    program: &CheckedFeaProgram,
    resolved: &ResolvedAnalysisStudy,
    input_sets: &[Vec<AuthoredStudyInputBinding>],
) -> Vec<RunDiagnostic> {
    let mut notices = Vec::<RunDiagnostic>::new();
    for inputs in input_sets {
        let Ok(realized) =
            resolved
                .study
                .realize_with_models(&resolved.models, &resolved.geometry, inputs)
        else {
            continue;
        };
        for notice in load_time_diagnostics(Some(program), &realized) {
            if !notices.contains(&notice) {
                notices.push(notice);
            }
        }
    }
    notices
}

fn push_notices(
    program: &CheckedFeaProgram,
    root: &LogicalSourcePath,
    kind: FeaSymbolKind,
    id: &str,
    notices: Vec<RunDiagnostic>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    diagnostics.extend(notices.into_iter().map(|notice| FeaDiagnostic {
        severity: FeaDiagnosticSeverity::Warning,
        ..FeaDiagnostic::error(
            notice.code,
            notice.message,
            FeaDiagnosticPhase::Lowering,
            declaration_location(program, root, kind, id),
        )
    }));
}

fn declaration_location(
    program: &CheckedFeaProgram,
    root: &LogicalSourcePath,
    kind: FeaSymbolKind,
    id: &str,
) -> Option<FeaDiagnosticLocation> {
    program
        .declarations
        .get(&(
            root.clone(),
            FeaSymbolKey {
                kind,
                name: id.to_string(),
            },
        ))
        .map(|declaration| FeaDiagnosticLocation {
            path: root.clone(),
            span: declaration.span,
        })
}

fn push(
    program: &CheckedFeaProgram,
    root: &LogicalSourcePath,
    kind: FeaSymbolKind,
    id: &str,
    issues: Vec<AdmissionIssue>,
    warnings: Vec<AdmissionWarning>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    let location = declaration_location(program, root, kind, id);
    let noun = match kind {
        FeaSymbolKind::Sweep => "sweep",
        _ => "study",
    };
    for issue in issues {
        let analysis = match kind {
            FeaSymbolKind::Study => refused_analysis(program, root, id, &issue),
            _ => None,
        };
        let location = analysis
            .map(|statement| FeaDiagnosticLocation {
                path: root.clone(),
                span: statement.span,
            })
            .or_else(|| location.clone());
        let mut diagnostic = FeaDiagnostic::error(
            issue.code,
            root_message(noun, id, issue.display_message()),
            FeaDiagnosticPhase::Lowering,
            location,
        );
        if let Some(pending) = issue.pending {
            diagnostic = diagnostic.with_label(format!("pending:{pending}"));
        }
        diagnostics.push(diagnostic);
    }
    for AdmissionWarning {
        diagnostic: warning,
        inputs,
    } in warnings
    {
        // The warning points at its first item, or at the study, and lists the lines of the others.
        let mut items = inputs
            .iter()
            .filter_map(|input| Some((declaration_of(program, input)?, &input.name)));
        let mut diagnostic = FeaDiagnostic::error(
            warning.code,
            root_message(noun, id, &warning.message),
            FeaDiagnosticPhase::Lowering,
            items
                .next()
                .map(|(first, _)| first)
                .or_else(|| location.clone()),
        );
        diagnostic.severity = FeaDiagnosticSeverity::Warning;
        for (location, name) in items {
            diagnostic = diagnostic.with_related(FeaRelatedDiagnostic {
                message: format!("`{name}` isn't used either"),
                location,
            });
        }
        diagnostics.push(diagnostic);
    }
}
