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
use runmat_analysis_core::AuthoredStudyInputBinding;
use runmat_analysis_fea::admission::{
    admit_accelerator_policy, admit_study, load_warnings, AdmissionIssue,
};
use runmat_analysis_fea::diagnostics::{
    FeaDiagnostic as RunDiagnostic, FeaDiagnosticSeverity as RunSeverity,
};
use runmat_analysis_fea::properties::undetermined_beam_stresses_of_study;
use runmat_analysis_language::{
    CheckedFeaProgram, FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase,
    FeaDiagnosticSeverity, FeaSymbolKey, FeaSymbolKind, GeometryInspection, LogicalSourcePath,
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
        push(
            program,
            root,
            FeaSymbolKind::Study,
            &id,
            issues,
            warnings,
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
        push(
            program,
            root,
            FeaSymbolKind::Sweep,
            &id,
            issues,
            warnings,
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

/// Admission issues and warnings over each input set the root realizes, deduplicated. A study
/// whose inputs cannot be realized without a sweep case is left to run time.
fn admit_resolved(
    resolved: &ResolvedAnalysisStudy,
    inspection: Option<&GeometryInspection>,
    input_sets: &[Vec<AuthoredStudyInputBinding>],
) -> (Vec<AdmissionIssue>, Vec<RunDiagnostic>) {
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
        for warning in load_warnings(&realized) {
            let warning = RunDiagnostic {
                code: warning.code.into(),
                severity: RunSeverity::Warning,
                message: warning.display_message(),
            };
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

fn push(
    program: &CheckedFeaProgram,
    root: &LogicalSourcePath,
    kind: FeaSymbolKind,
    id: &str,
    issues: Vec<AdmissionIssue>,
    warnings: Vec<RunDiagnostic>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    let location = program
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
        });
    let noun = match kind {
        FeaSymbolKind::Sweep => "sweep",
        _ => "study",
    };
    for issue in issues {
        let mut diagnostic = FeaDiagnostic::error(
            issue.code,
            root_message(noun, id, issue.display_message()),
            FeaDiagnosticPhase::Lowering,
            location.clone(),
        );
        if let Some(pending) = issue.pending {
            diagnostic = diagnostic.with_label(format!("pending:{pending}"));
        }
        diagnostics.push(diagnostic);
    }
    for warning in warnings {
        let mut diagnostic = FeaDiagnostic::error(
            warning.code,
            root_message(noun, id, &warning.message),
            FeaDiagnosticPhase::Lowering,
            location.clone(),
        );
        diagnostic.severity = FeaDiagnosticSeverity::Warning;
        diagnostics.push(diagnostic);
    }
}
