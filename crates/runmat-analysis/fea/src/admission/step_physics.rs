//! Which constraints and boundaries of a model no analysis of the study uses.
//!
//! A structural solve reads the structural part of its model and runs past the rest. The study
//! runs as written, and `check` and the result name each item it leaves out. A solve sees one
//! analysis only, so this is decided here, where all are known.

use runmat_analysis_core::{
    AnalysisConstraint, AnalysisModel, AnalysisProcedure, AuthoredBoundaryKind,
    AuthoredConstraintKind, BoundaryOperator, CoupledPhysicsFamily, PhysicsFamily, ProcedureStep,
    RealizedStudy,
};

use super::{study::AdmissionIssue, thermal_stress::listed};
use crate::diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity};

/// Code of the `check` warning that no analysis uses a constraint or boundary.
pub const UNUSED_INPUT_CODE: &str = "fea.admission.unused_input";
/// Code of the same warning in a result.
pub const INPUT_NOT_USED_CODE: &str = "FEA_INPUT_NOT_USED";

/// The names a message lists before it counts the rest.
const LISTED_NAMES: usize = 4;

/// The physics a constraint or boundary belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Physics {
    Structural,
    Thermal,
    Other,
}

/// The physics whose items of this kind `step` uses or answers for. `None` where the solver
/// refuses what it can't use with rules of its own.
fn step_physics(step: &ProcedureStep, kind: InputKind) -> Option<&'static [Physics]> {
    match step.family {
        PhysicsFamily::Structural
            if step.procedure == AnalysisProcedure::Impact
                || (step.procedure == AnalysisProcedure::Nonlinear
                    && kind == InputKind::Boundary) =>
        {
            None
        }
        PhysicsFamily::Structural => Some(&[Physics::Structural]),
        // The thermal stress rules refuse or name the thermal inputs of these steps.
        PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical) => {
            Some(&[Physics::Structural, Physics::Thermal])
        }
        _ => None,
    }
}

fn authored_constraint_physics(kind: &AuthoredConstraintKind) -> Physics {
    use AuthoredConstraintKind as Kind;
    match kind {
        Kind::StructuralFixed { .. }
        | Kind::StructuralSymmetry { .. }
        | Kind::StructuralAntisymmetry { .. }
        | Kind::StructuralPrescribed(_)
        | Kind::StructuralPrescribedMotion(_)
        | Kind::StructuralNormalDisplacement { .. }
        | Kind::StructuralRigidCoupling(_)
        | Kind::StructuralDistributingCoupling(_)
        | Kind::StructuralTie(_)
        | Kind::StructuralPeriodic(_)
        | Kind::StructuralEquation(_) => Physics::Structural,
        Kind::ThermalTemperature { .. }
        | Kind::ThermalPeriodic(_)
        | Kind::ThermalTie(_)
        | Kind::ThermalAffineJump(_) => Physics::Thermal,
        _ => Physics::Other,
    }
}

fn constraint_physics(constraint: &AnalysisConstraint) -> Physics {
    match constraint {
        AnalysisConstraint::Structural(_) => Physics::Structural,
        AnalysisConstraint::Thermal(_) => Physics::Thermal,
        _ => Physics::Other,
    }
}

fn authored_boundary_physics(kind: &AuthoredBoundaryKind) -> Physics {
    match kind {
        AuthoredBoundaryKind::StructuralPressure { .. } => Physics::Structural,
        AuthoredBoundaryKind::ThermalHeatFlux { .. }
        | AuthoredBoundaryKind::ThermalConvection { .. }
        | AuthoredBoundaryKind::ThermalRadiation { .. } => Physics::Thermal,
        _ => Physics::Other,
    }
}

fn boundary_physics(operator: &BoundaryOperator) -> Physics {
    match operator {
        BoundaryOperator::StructuralPressure { .. } => Physics::Structural,
        BoundaryOperator::ThermalHeatFlux { .. }
        | BoundaryOperator::ThermalConvection { .. }
        | BoundaryOperator::ThermalRadiation { .. } => Physics::Thermal,
        _ => Physics::Other,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    Constraint,
    Boundary,
}

/// Where a constraint or boundary is declared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnusedInput {
    pub module_path: String,
    pub model_id: String,
    pub kind: InputKind,
    pub name: String,
}

/// One warning and the items it is about, in the order of its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputWarning {
    pub issue: AdmissionIssue,
    pub inputs: Vec<UnusedInput>,
}

/// Whether no analysis of the study uses items of this kind and physics, and every one runs
/// past them.
fn is_unused(steps: &[ProcedureStep], kind: InputKind, physics: Physics) -> bool {
    !steps.is_empty()
        && steps
            .iter()
            .all(|step| step_physics(step, kind).is_some_and(|used| !used.contains(&physics)))
}

/// `` `a` ``, `` `a` and `b` ``, `` `a`, `b`, `c` and 4 more ``.
fn names<'a>(names: impl Iterator<Item = &'a str>) -> String {
    let mut names = names.map(|name| format!("`{name}`")).collect::<Vec<_>>();
    if names.len() > LISTED_NAMES {
        let rest = names.split_off(LISTED_NAMES - 1);
        names.push(format!("{} more", rest.len()));
    }
    listed(&names)
}

/// "thermal constraints `a` and `b` and thermal boundary `c`".
fn described(constraints: &[&str], boundaries: &[&str]) -> String {
    let groups = [
        ("constraint", "constraints", constraints),
        ("boundary", "boundaries", boundaries),
    ]
    .into_iter()
    .filter(|(_, _, items)| !items.is_empty())
    .map(|(one, several, items)| {
        let kind = if items.len() == 1 { one } else { several };
        format!("thermal {kind} {}", names(items.iter().copied()))
    })
    .collect::<Vec<_>>();
    listed(&groups)
}

const SOLVED_TEMPERATURE: &str = "solve the temperature in a `thermal steady` analysis";

/// What the results lack without the heat, and how to include it. The lines run as written.
fn without_heat(steps: &[ProcedureStep]) -> String {
    let all = |procedure| steps.iter().all(|step| step.procedure == procedure);
    if all(AnalysisProcedure::Static) {
        return format!("and the stresses contain no thermal stress. To include it, {SOLVED_TEMPERATURE} and read it in a `thermomechanical preload` analysis.");
    }
    if all(AnalysisProcedure::ModalExtraction) {
        return format!("and the frequencies don't include thermal stress. To include it, {SOLVED_TEMPERATURE}, read it in a `thermomechanical preload` analysis, and find the frequencies with `structural prestressed_modal`.");
    }
    let their = if steps.len() == 1 { "its" } else { "their" };
    let lacking = format!("and {their} results contain no effect of the heat.");
    if steps
        .iter()
        .any(|step| step.procedure == AnalysisProcedure::Static)
    {
        format!("{lacking} To include thermal stress, {SOLVED_TEMPERATURE} and read it in a `thermomechanical preload` analysis.")
    } else {
        lacking
    }
}

/// The warning about unused thermal items, for `check` and the result alike.
fn thermal_message(steps: &[ProcedureStep], constraints: &[&str], boundaries: &[&str]) -> String {
    let analyses = names(steps.iter().map(|step| step.step_id.as_str()));
    let subject = if steps.len() == 1 {
        format!("Analysis {analyses} is purely structural, so it doesn't use")
    } else {
        format!("Analyses {analyses} are purely structural, so they don't use")
    };
    format!(
        "{subject} {}, {}",
        described(constraints, boundaries),
        without_heat(steps)
    )
}

/// The items of a study before its solve that no analysis uses. The study runs as written.
pub fn unused_input_warnings(study: &RealizedStudy) -> Vec<InputWarning> {
    let steps = &study.sequence.steps;
    let models = || std::iter::once(&study.model).chain(&study.included_models);
    let constraints = models().flat_map(|model| {
        model
            .constraints
            .iter()
            .filter(|constraint| authored_constraint_physics(&constraint.kind) == Physics::Thermal)
            .map(move |constraint| (model, InputKind::Constraint, &constraint.constraint_id))
    });
    let boundaries = models().flat_map(|model| {
        model
            .boundaries
            .iter()
            .filter(|boundary| authored_boundary_physics(&boundary.kind) == Physics::Thermal)
            .map(move |boundary| (model, InputKind::Boundary, &boundary.boundary_id))
    });
    let inputs = constraints
        .chain(boundaries)
        .filter(|(_, kind, _)| is_unused(steps, *kind, Physics::Thermal))
        .map(|(model, kind, name)| UnusedInput {
            module_path: model.module_path.clone(),
            model_id: model.model_id.clone(),
            kind,
            name: name.clone(),
        })
        .collect::<Vec<_>>();
    if inputs.is_empty() {
        return Vec::new();
    }
    let of = |kind| {
        inputs
            .iter()
            .filter(|input| input.kind == kind)
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>()
    };
    let message = thermal_message(steps, &of(InputKind::Constraint), &of(InputKind::Boundary));
    vec![InputWarning {
        issue: AdmissionIssue {
            code: UNUSED_INPUT_CODE,
            pending: None,
            message,
        },
        inputs,
    }]
}

/// The same warnings for the result of a compiled study.
pub fn unused_input_diagnostics(model: &AnalysisModel) -> Vec<FeaDiagnostic> {
    let steps = &model.sequence.steps;
    let unused = |kind| is_unused(steps, kind, Physics::Thermal);
    let constraints = model
        .constraints
        .iter()
        .filter(|constraint| {
            constraint_physics(constraint) == Physics::Thermal && unused(InputKind::Constraint)
        })
        .map(AnalysisConstraint::constraint_id)
        .collect::<Vec<_>>();
    let boundaries = model
        .boundaries
        .iter()
        .filter(|boundary| {
            boundary_physics(&boundary.operator) == Physics::Thermal && unused(InputKind::Boundary)
        })
        .map(|boundary| boundary.boundary_id.as_str())
        .collect::<Vec<_>>();
    if constraints.is_empty() && boundaries.is_empty() {
        return Vec::new();
    }
    vec![FeaDiagnostic {
        code: INPUT_NOT_USED_CODE.into(),
        severity: FeaDiagnosticSeverity::Warning,
        message: thermal_message(steps, &constraints, &boundaries),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(steps: Vec<ProcedureStep>) -> String {
        thermal_message(&steps, &["hot"], &[])
    }

    #[test]
    fn a_study_with_a_step_that_takes_the_heat_has_no_unused_thermal_input() {
        let stress = || ProcedureStep::structural_static("stress");
        let mut thermal_stress = stress();
        thermal_stress.family = PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical);
        let unused = |steps: &[ProcedureStep], physics| {
            [InputKind::Constraint, InputKind::Boundary].map(|kind| is_unused(steps, kind, physics))
        };
        let heat = |steps: &[ProcedureStep]| unused(steps, Physics::Thermal);
        assert_eq!(heat(&[stress()]), [true; 2]);
        assert_eq!(unused(&[stress()], Physics::Structural), [false; 2]);
        assert_eq!(heat(&[stress(), thermal_stress]), [false; 2]);
        assert_eq!(
            heat(&[ProcedureStep::thermal_transient("heat"), stress()]),
            [false; 2]
        );
        assert_eq!(heat(&[]), [false; 2]);
        // The nonlinear solver refuses foreign boundaries and runs past foreign constraints.
        assert_eq!(
            heat(&[ProcedureStep::structural_nonlinear("pull")]),
            [true, false]
        );
    }

    #[test]
    fn a_long_list_counts_the_rest() {
        assert_eq!(
            described(&["a"], &["b"]),
            "thermal constraint `a` and thermal boundary `b`"
        );
        assert_eq!(
            described(&["a", "b", "c", "d"], &[]),
            "thermal constraints `a`, `b`, `c` and `d`"
        );
        assert_eq!(
            described(&["a", "b", "c", "d", "e", "f"], &[]),
            "thermal constraints `a`, `b`, `c` and 3 more"
        );
    }

    #[test]
    fn several_analyses_are_named_together() {
        let stress = || ProcedureStep::structural_static("stress");
        let transient = ProcedureStep::structural_transient("shake");
        assert_eq!(
            message(vec![transient.clone()]),
            "Analysis `shake` is purely structural, so it doesn't use thermal constraint `hot`, and its results contain no effect of the heat."
        );
        assert_eq!(
            message(vec![stress(), transient]),
            "Analyses `stress` and `shake` are purely structural, so they don't use thermal constraint `hot`, and their results contain no effect of the heat. To include thermal stress, solve the temperature in a `thermal steady` analysis and read it in a `thermomechanical preload` analysis."
        );
    }
}
