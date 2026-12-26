//! Which loads an analysis takes from its model.
//!
//! Every analysis applies the load cases it lists, or all of them. A case may hold loads of
//! several physics, so an analysis can apply a load it has no use for. If another analysis of the
//! study uses that load, this one leaves it out. If none does, the study is refused with the name
//! of the load. A solve sees one analysis only, so both are decided here, where all are known.

use std::collections::BTreeMap;

use runmat_analysis_core::{
    AnalysisModel, AnalysisProcedure, AuthoredExcitationKind as Kind, CoupledPhysicsFamily,
    ElectromagneticDomain, ExcitationAction, ExcitationCaseActivation, ExcitationCaseSelection,
    PhysicsFamily, ProcedureStep, RealizedStudy, StepObjectRef,
};

use super::study::AdmissionIssue;
use crate::diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity};

/// Code of the refusal of a load that is applied and that no analysis can use.
pub const UNUSABLE_LOAD_CODE: &str = "fea.admission.unusable_load";
/// Code of the refusal of a prescribed temperature in a step that reads a solved one.
pub const SECOND_TEMPERATURE_CODE: &str = "fea.admission.second_temperature";
/// Code of the warning that an analysis lists a load case and uses none of its loads.
pub const UNUSED_LOAD_CASE_CODE: &str = "fea.admission.unused_load_case";
/// Code of the `check` warning that no analysis reads a load it applies.
pub const UNREAD_LOAD_CODE: &str = "fea.admission.unread_load";
/// Code of the same warning in a result.
pub const LOAD_NOT_READ_CODE: &str = "FEA_LOAD_NOT_READ";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadUse {
    /// The load enters the solve.
    Taken,
    /// The solve runs and doesn't read the load.
    NotRead,
    /// The solver rejects the load.
    Rejected,
    /// A prescribed temperature in a step that reads a solved one.
    SecondTemperature,
}

const fn taken_or_rejected(taken: bool) -> LoadUse {
    if taken {
        LoadUse::Taken
    } else {
        LoadUse::Rejected
    }
}

const fn is_mechanical(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::Force | Kind::Moment | Kind::Traction | Kind::Pressure | Kind::BodyForce
    )
}

const fn is_thermal(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::HeatGeneration | Kind::HeatFlux | Kind::TemperatureField | Kind::AmbientTemperature
    )
}

const fn is_flow(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::BodyForce | Kind::MassFlow | Kind::InletVelocity | Kind::WallMotion
    )
}

/// What the solver of `step` does with a load of this kind.
fn load_use(
    step: &ProcedureStep,
    electromagnetic: Option<&ElectromagneticDomain>,
    kind: Kind,
) -> LoadUse {
    match step.family {
        // The impact and nonlinear solvers refuse what they can't use with rules of their own.
        PhysicsFamily::Structural
        | PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical)
            if matches!(
                step.procedure,
                AnalysisProcedure::Impact | AnalysisProcedure::Nonlinear
            ) =>
        {
            LoadUse::Taken
        }
        PhysicsFamily::Structural => taken_or_rejected(is_mechanical(kind)),
        PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical) => match kind {
            Kind::TemperatureField if super::thermal_stress::reads_thermal_state(step) => {
                LoadUse::SecondTemperature
            }
            Kind::TemperatureField => LoadUse::Taken,
            _ => taken_or_rejected(is_mechanical(kind)),
        },
        PhysicsFamily::Thermal => taken_or_rejected(is_thermal(kind)),
        PhysicsFamily::Fluid
        | PhysicsFamily::Coupled(CoupledPhysicsFamily::FluidStructureInteraction) => {
            taken_or_rejected(is_flow(kind))
        }
        PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer) => taken_or_rejected(
            is_flow(kind) || matches!(kind, Kind::HeatGeneration | Kind::HeatFlux),
        ),
        PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal) => match kind {
            Kind::MagneticVolumeCurrentDensity => LoadUse::NotRead,
            _ => taken_or_rejected(is_thermal(kind) || kind == Kind::ElectricCurrent),
        },
        PhysicsFamily::Acoustic => taken_or_rejected(
            step.procedure != AnalysisProcedure::ModalExtraction
                && matches!(
                    kind,
                    Kind::AcousticPressure
                        | Kind::AcousticIncidentPressure
                        | Kind::NormalVelocity
                        | Kind::VolumeVelocity
                ),
        ),
        PhysicsFamily::Electromagnetic => match (step.procedure, electromagnetic) {
            (AnalysisProcedure::HarmonicResponse, _) => taken_or_rejected(matches!(
                kind,
                Kind::MagneticVolumeCurrentDensity | Kind::ElectricCurrent | Kind::TerminalVoltage
            )),
            (AnalysisProcedure::Static, Some(ElectromagneticDomain::Static { .. })) => {
                taken_or_rejected(matches!(
                    kind,
                    Kind::ElectricChargeDensity
                        | Kind::ElectricCurrent
                        | Kind::TerminalVoltage
                        | Kind::ElectricCharge
                        | Kind::CurrentDensity
                ))
            }
            (AnalysisProcedure::Static, Some(ElectromagneticDomain::Magnetostatic { .. })) => {
                taken_or_rejected(matches!(
                    kind,
                    Kind::MagneticVolumeCurrentDensity | Kind::MagneticVectorPotential
                ))
            }
            _ => LoadUse::Taken,
        },
    }
}

/// The word a study writes for a load of this kind.
const fn written_kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Force => "force",
        Kind::Moment => "moment",
        Kind::Traction => "traction",
        Kind::Pressure => "pressure",
        Kind::BodyForce => "body_force",
        Kind::HeatGeneration => "heat_generation",
        Kind::HeatFlux => "heat_flux",
        Kind::TemperatureField => "temperature_field",
        Kind::AmbientTemperature => "ambient_temperature",
        Kind::TerminalVoltage => "terminal_voltage",
        Kind::ElectricCurrent => "electric_current",
        Kind::ElectricCharge => "electric_charge",
        Kind::ElectricChargeDensity => "electric_charge_density",
        Kind::CurrentDensity => "current_density",
        Kind::MagneticVolumeCurrentDensity => "magnetic_volume_current_density",
        Kind::MagneticVectorPotential => "magnetic_vector_potential",
        Kind::AcousticPressure => "acoustic_pressure",
        Kind::AcousticIncidentPressure => "incident_pressure",
        Kind::NormalVelocity => "normal_velocity",
        Kind::VolumeVelocity => "volume_velocity",
        Kind::InletVelocity => "inlet_velocity",
        Kind::MassFlow => "mass_flow",
        Kind::WallMotion => "wall_motion",
    }
}

/// A load as an authored study and a compiled model both have it.
struct Load<'a> {
    id: &'a str,
    kind: Kind,
    active_step_ids: &'a [String],
}

struct Case<'a> {
    id: &'a str,
    load_ids: Vec<&'a str>,
    activation: &'a ExcitationCaseActivation,
}

/// A load of the study and what each analysis that applies it does with it.
struct AppliedLoad<'a> {
    load: Load<'a>,
    steps: Vec<(&'a ProcedureStep, LoadUse)>,
}

impl<'a> AppliedLoad<'a> {
    fn steps_that(&self, wanted: LoadUse) -> impl Iterator<Item = &'a ProcedureStep> + '_ {
        self.steps
            .iter()
            .filter(move |(_, load_use)| *load_use == wanted)
            .map(|(step, _)| *step)
    }

    fn is_used(&self) -> bool {
        self.steps_that(LoadUse::Taken).next().is_some()
    }

    /// Whether every step that applies the load runs without reading it.
    fn is_silently_unread(&self) -> bool {
        !self.steps.is_empty()
            && self
                .steps
                .iter()
                .all(|(_, load_use)| *load_use == LoadUse::NotRead)
    }
}

/// Whether a load case of `step` applies `load`: the rule of
/// [`crate::excitation::active_actions`] for a study that is not compiled yet.
fn applies(step: &ProcedureStep, load: &Load<'_>, cases: &[Case<'_>]) -> bool {
    let id = step.step_id.as_str();
    (load.active_step_ids.is_empty() || load.active_step_ids.iter().any(|active| active == id))
        && step.object_is_active(&StepObjectRef::Excitation(load.id.to_string()))
        && cases.iter().any(|case| {
            case.load_ids.contains(&load.id)
                && match case.activation {
                    ExcitationCaseActivation::Always => true,
                    ExcitationCaseActivation::Steps(steps) => steps.iter().any(|step| step == id),
                    ExcitationCaseActivation::MutuallyExclusiveGroup { .. } => false,
                }
                && match &step.excitation_case_selection {
                    ExcitationCaseSelection::All => true,
                    ExcitationCaseSelection::Only(selected) => {
                        selected.iter().any(|selected| selected.0 == case.id)
                    }
                }
        })
}

/// The loads and load cases of a study, and its analyses.
struct StudyLoads<'a> {
    applied: Vec<AppliedLoad<'a>>,
    cases: Vec<Case<'a>>,
    steps: &'a [ProcedureStep],
}

impl<'a> StudyLoads<'a> {
    fn new(
        loads: impl Iterator<Item = Load<'a>>,
        cases: Vec<Case<'a>>,
        steps: &'a [ProcedureStep],
        electromagnetic: Option<&ElectromagneticDomain>,
    ) -> Self {
        let applied = loads
            .map(|load| AppliedLoad {
                steps: steps
                    .iter()
                    .filter(|step| applies(step, &load, &cases))
                    .map(|step| (step, load_use(step, electromagnetic, load.kind)))
                    .collect(),
                load,
            })
            .collect();
        Self {
            applied,
            cases,
            steps,
        }
    }

    fn of_study(study: &'a RealizedStudy) -> Self {
        let models = || std::iter::once(&study.model).chain(&study.included_models);
        Self::new(
            models()
                .flat_map(|model| &model.excitations)
                .map(|load| Load {
                    id: &load.excitation_id,
                    kind: load.kind,
                    active_step_ids: &load.active_step_ids,
                }),
            models()
                .flat_map(|model| &model.excitation_cases)
                .map(|case| Case {
                    id: &case.case_id,
                    load_ids: case.excitation_ids.iter().map(String::as_str).collect(),
                    activation: &case.activation,
                })
                .collect(),
            &study.sequence.steps,
            models().find_map(|model| model.electromagnetic.as_ref()),
        )
    }

    fn of_model(model: &'a AnalysisModel) -> Self {
        Self::new(
            model.excitations.iter().map(|action| {
                let load = action.excitation();
                Load {
                    id: &load.excitation_id.0,
                    kind: action_kind(action),
                    active_step_ids: &load.active_step_ids,
                }
            }),
            model
                .excitation_cases
                .iter()
                .map(|case| Case {
                    id: &case.case_id.0,
                    load_ids: case.action_ids.iter().map(|id| id.0.as_str()).collect(),
                    activation: &case.activation,
                })
                .collect(),
            &model.sequence.steps,
            model.electromagnetic.as_ref(),
        )
    }

    /// One statement for each load that is applied, rejected by no analysis and read by none.
    fn unread(&self) -> impl Iterator<Item = String> + '_ {
        self.applied
            .iter()
            .filter(|applied| applied.is_silently_unread())
            .map(|applied| {
                format!(
                    "`{}` ({}) is applied in {} but not read there: the result doesn't include it",
                    applied.load.id,
                    written_kind(applied.load.kind),
                    listed_steps(applied.steps_that(LoadUse::NotRead)),
                )
            })
    }
}

const fn action_kind(action: &ExcitationAction) -> Kind {
    match action {
        ExcitationAction::Force(_) => Kind::Force,
        ExcitationAction::Moment(_) => Kind::Moment,
        ExcitationAction::Traction(_) => Kind::Traction,
        ExcitationAction::Pressure(_) => Kind::Pressure,
        ExcitationAction::BodyForce(_) => Kind::BodyForce,
        ExcitationAction::HeatGeneration(_) => Kind::HeatGeneration,
        ExcitationAction::HeatFlux(_) => Kind::HeatFlux,
        ExcitationAction::TemperatureField(_) => Kind::TemperatureField,
        ExcitationAction::AmbientTemperature(_) => Kind::AmbientTemperature,
        ExcitationAction::TerminalVoltage(_) => Kind::TerminalVoltage,
        ExcitationAction::ElectricCurrent(_) => Kind::ElectricCurrent,
        ExcitationAction::ElectricCharge(_) => Kind::ElectricCharge,
        ExcitationAction::ElectricChargeDensity(_) => Kind::ElectricChargeDensity,
        ExcitationAction::CurrentDensity(_) => Kind::CurrentDensity,
        ExcitationAction::MagneticVolumeCurrentDensity(_) => Kind::MagneticVolumeCurrentDensity,
        ExcitationAction::MagneticVectorPotential(_) => Kind::MagneticVectorPotential,
        ExcitationAction::AcousticPressure(_) => Kind::AcousticPressure,
        ExcitationAction::AcousticIncidentPressure(_) => Kind::AcousticIncidentPressure,
        ExcitationAction::NormalVelocity(_) => Kind::NormalVelocity,
        ExcitationAction::VolumeVelocity(_) => Kind::VolumeVelocity,
        ExcitationAction::InletVelocity(_) => Kind::InletVelocity,
        ExcitationAction::MassFlow(_) => Kind::MassFlow,
        ExcitationAction::WallMotion(_) => Kind::WallMotion,
    }
}

/// `` `a` ``, `` `a` and `b` ``, `` `a`, `b` and `c` ``.
fn listed_steps<'a>(steps: impl Iterator<Item = &'a ProcedureStep>) -> String {
    let names = steps
        .map(|step| format!("`{}`", step.step_id.as_str()))
        .collect::<Vec<_>>();
    match names.as_slice() {
        [first @ .., last] if !first.is_empty() => format!("{} and {last}", first.join(", ")),
        _ => names.concat(),
    }
}

/// Refuses each load that an analysis applies and rejects and that no analysis uses.
pub(super) fn admit_step_loads(study: &RealizedStudy, issues: &mut Vec<AdmissionIssue>) {
    // The refusal of unread thermal inputs already says what to do with the heat.
    let heat_refused = issues
        .iter()
        .any(|issue| issue.code == super::UNREAD_THERMAL_INPUT_CODE);
    for applied in StudyLoads::of_study(study).applied {
        let kind = applied.load.kind;
        for step in applied.steps_that(LoadUse::SecondTemperature) {
            let step = step.step_id.as_str();
            issues.push(AdmissionIssue {
                code: SECOND_TEMPERATURE_CODE,
                pending: None,
                message: format!(
                    "`{step}` has two temperatures: the solved one of its `temperature` line, and `{}` (temperature_field). To use the solved one, leave the load out with `load_cases` in `{step}`. To use the load, write `thermomechanical steady` without a `temperature` line in `{step}`",
                    applied.load.id,
                ),
            });
        }
        if applied.is_used()
            || applied.steps_that(LoadUse::Rejected).next().is_none()
            || (heat_refused && is_thermal(kind))
        {
            continue;
        }
        let steps = listed_steps(applied.steps_that(LoadUse::Rejected));
        issues.push(AdmissionIssue {
            code: UNUSABLE_LOAD_CODE,
            pending: None,
            message: format!(
                "no analysis of this study can use `{}` ({}), which is applied in {steps}. Add an analysis that uses it, or leave it out with `load_cases` in {steps}",
                applied.load.id,
                written_kind(kind),
            ),
        });
    }
}

/// What an analysis applies without effect: a load that no analysis reads, and a listed load
/// case none of whose loads the analysis can use while another one uses them. The study runs as
/// written.
pub fn load_warnings(study: &RealizedStudy) -> Vec<AdmissionIssue> {
    let loads = StudyLoads::of_study(study);
    let warning = |code, message| AdmissionIssue {
        code,
        pending: None,
        message,
    };
    let mut warnings = loads
        .unread()
        .map(|message| warning(UNREAD_LOAD_CODE, message))
        .collect::<Vec<_>>();
    for step in loads.steps {
        let ExcitationCaseSelection::Only(selected) = &step.excitation_case_selection else {
            continue;
        };
        for case in loads
            .cases
            .iter()
            .filter(|case| selected.iter().any(|id| id.0 == case.id))
        {
            let held = || {
                loads
                    .applied
                    .iter()
                    .filter(|applied| case.load_ids.contains(&applied.load.id))
            };
            let left_out = |applied: &AppliedLoad<'_>| {
                applied.is_used()
                    && applied
                        .steps_that(LoadUse::Rejected)
                        .any(|other| other.step_id == step.step_id)
            };
            if !held().all(left_out) {
                continue;
            }
            let users = listed_steps(loads.steps.iter().filter(|other| {
                held().any(|applied| {
                    applied
                        .steps_that(LoadUse::Taken)
                        .any(|user| user.step_id == other.step_id)
                })
            }));
            let step = step.step_id.as_str();
            warnings.push(warning(
                UNUSED_LOAD_CASE_CODE,
                format!(
                    "`{step}` lists `{}` but can't use any of its loads, so the case has no effect in `{step}`. The loads are used in {users}",
                    case.id,
                ),
            ));
        }
    }
    warnings
}

/// The loads of a compiled study that no analysis reads, as diagnostics of its result.
pub fn unread_load_diagnostics(model: &AnalysisModel) -> Vec<FeaDiagnostic> {
    StudyLoads::of_model(model)
        .unread()
        .map(|message| FeaDiagnostic {
            code: LOAD_NOT_READ_CODE.into(),
            severity: FeaDiagnosticSeverity::Warning,
            message,
        })
        .collect()
}

/// Limits each load that some analysis uses and another one rejects to the analyses that don't
/// reject it. All other loads stay as written.
pub(crate) fn leave_rejected_loads_out(study: &RealizedStudy, model: &mut AnalysisModel) {
    let loads = StudyLoads::of_study(study);
    let limited = loads
        .applied
        .iter()
        .filter(|applied| {
            applied.is_used() && applied.steps_that(LoadUse::Rejected).next().is_some()
        })
        .map(|applied| {
            let kept = applied
                .steps
                .iter()
                .filter(|(_, load_use)| *load_use != LoadUse::Rejected)
                .map(|(step, _)| step.step_id.as_str().to_string())
                .collect::<Vec<_>>();
            (applied.load.id, kept)
        })
        .collect::<BTreeMap<_, _>>();
    for action in &mut model.excitations {
        let excitation = action.excitation_mut();
        if let Some(kept) = limited.get(excitation.excitation_id.0.as_str()) {
            excitation.active_step_ids.clone_from(kept);
        }
    }
}
