//! What the J2 solid solver takes. [`refusal`] is the one rule: `runmat check` applies it to the
//! realized study before meshing, and the solver applies it to the compiled model.

use runmat_analysis_core::{
    AnalysisModel, AuthoredExcitationKind, CoupledPhysicsFamily, ExcitationAction,
    ExcitationKinematics, PhysicalSignal, PhysicsFamily, ProcedureStep, RealizedStudy,
    SignalDomainKind, SignalId, StructuralKinematics,
};

use super::study::{StaticRule, MODULUS_TEMPERATURE_CODE};

pub const NONLINEAR_SOLID_CODE: &str = "fea.admission.nonlinear_solid";

const fn rule(message: &'static str) -> StaticRule {
    StaticRule {
        code: NONLINEAR_SOLID_CODE,
        pending: None,
        message,
    }
}

const TEMPERATURE_MISSING: StaticRule = rule("a `thermomechanical nonlinear` analysis needs a prescribed temperature: declare `thermomechanical { reference_temperature = ... }` in the model and a load with `temperature_field`");
const TEMPERATURE_UNUSED: StaticRule = rule("a `structural nonlinear` analysis takes no temperature: use `thermomechanical nonlinear` for a solid that yields under thermal strain");
const OTHER_DOMAIN: StaticRule = rule("a nonlinear structural analysis solves no heat transfer or electromagnetic field: remove the model's `thermal` or `electromagnetic` domain");
const INITIAL_CONDITION: StaticRule = rule("a nonlinear structural analysis starts from an unloaded, unyielded body and takes no initial conditions");
const BOUNDARY: StaticRule = rule("a nonlinear structural analysis takes no convection, radiation, heat flux or other natural boundary: apply mechanical loads as force, traction, pressure or body force");
const CONNECTOR: StaticRule =
    rule("a nonlinear structural analysis does not support springs, dashpots or foundations");
const THERMAL_CONTACT: StaticRule =
    rule("a `thermomechanical nonlinear` analysis does not support contact or other interfaces");
const LOAD: StaticRule = rule("a nonlinear structural analysis takes force, traction, pressure and body-force loads, and a prescribed temperature field when it is thermomechanical");
const FOLLOWER: StaticRule = rule("follower loads change direction with the deformed surface and require `kinematics = large_deformation`");
const VARYING_LOAD: StaticRule = rule("a nonlinear structural analysis scales constant loads by its load factor; time-varying and generated signals are not supported");

/// `admit_study` names the material and its coefficient; this is the same limit for a compiled
/// model that never passed through it.
const VARYING_MODULUS: StaticRule = StaticRule {
    code: MODULUS_TEMPERATURE_CODE,
    pending: None,
    message: "a `thermomechanical nonlinear` analysis holds the elastic modulus constant: set every material's `modulus_temperature_coefficient` to `0 K^-1`, or run a `thermomechanical steady` analysis",
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadKind {
    Mechanical,
    Temperature,
    Other,
}

struct Load {
    kind: LoadKind,
    follower: bool,
    varying: bool,
}

/// The facts the rule reads, taken from the authored study or the compiled model.
struct Input<'a> {
    step: &'a ProcedureStep,
    thermomechanical_domain: bool,
    other_domain: bool,
    initial_conditions: bool,
    boundaries: bool,
    connectors: bool,
    interfaces: bool,
    loads: Vec<Load>,
}

fn refusal(input: &Input<'_>) -> Option<StaticRule> {
    let thermomechanical =
        input.step.family == PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical);
    let heated = input
        .loads
        .iter()
        .any(|load| load.kind == LoadKind::Temperature);
    let large = input.step.structural_kinematics() == StructuralKinematics::LargeDeformation;
    [
        (
            thermomechanical && !(heated && input.thermomechanical_domain),
            TEMPERATURE_MISSING,
        ),
        (
            !thermomechanical && (heated || input.thermomechanical_domain),
            TEMPERATURE_UNUSED,
        ),
        (input.other_domain, OTHER_DOMAIN),
        (input.initial_conditions, INITIAL_CONDITION),
        (input.boundaries, BOUNDARY),
        (input.connectors, CONNECTOR),
        (thermomechanical && input.interfaces, THERMAL_CONTACT),
        (
            input.loads.iter().any(|load| load.kind == LoadKind::Other),
            LOAD,
        ),
        (
            !large && input.loads.iter().any(|load| load.follower),
            FOLLOWER,
        ),
        (input.loads.iter().any(|load| load.varying), VARYING_LOAD),
    ]
    .into_iter()
    .find_map(|(refused, rule)| refused.then_some(rule))
}

/// Whether a signal changes during the step. An unknown signal is reported by its own check.
fn varying<'a>(mut signals: impl Iterator<Item = &'a PhysicalSignal>, id: &SignalId) -> bool {
    signals
        .find(|signal| signal.signal_id() == id)
        .is_some_and(|signal| {
            signal.domain() != SignalDomainKind::Constant || signal.generator().is_some()
        })
}

/// Apply the rule to an authored study, before meshing.
pub(super) fn authored_refusal(realized: &RealizedStudy) -> Option<StaticRule> {
    let step = realized.sequence.steps.first()?;
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    refusal(&Input {
        step,
        thermomechanical_domain: models().any(|m| m.thermo_mechanical.is_some()),
        other_domain: models().any(|m| m.thermal.is_some() || m.electromagnetic.is_some()),
        initial_conditions: models().any(|m| !m.initial_conditions.is_empty()),
        boundaries: models().any(|m| !m.boundaries.is_empty()),
        connectors: models().any(|m| !m.connectors.is_empty()),
        interfaces: models().any(|m| !m.interfaces.is_empty()),
        loads: models()
            .flat_map(|m| &m.excitations)
            .map(|load| Load {
                kind: match load.kind {
                    AuthoredExcitationKind::Force
                    | AuthoredExcitationKind::Traction
                    | AuthoredExcitationKind::Pressure
                    | AuthoredExcitationKind::BodyForce => LoadKind::Mechanical,
                    AuthoredExcitationKind::TemperatureField => LoadKind::Temperature,
                    _ => LoadKind::Other,
                },
                follower: load.kinematics == ExcitationKinematics::Follower,
                varying: varying(models().flat_map(|m| &m.signals), &load.signal_id),
            })
            .collect(),
    })
}

/// Apply the same rule to the compiled model of one nonlinear step, and refuse a modulus that
/// changes with temperature: the solve would integrate the stress with the modulus at the
/// reference temperature.
pub(crate) fn compiled_refusal(model: &AnalysisModel, step: &ProcedureStep) -> Option<StaticRule> {
    if step.family == PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical)
        && model
            .materials
            .iter()
            .any(|material| material.temperature_elasticity().is_some())
    {
        return Some(VARYING_MODULUS);
    }
    refusal(&Input {
        step,
        thermomechanical_domain: model.thermo_mechanical.is_some(),
        other_domain: model.thermal.is_some() || model.electromagnetic.is_some(),
        initial_conditions: !model.initial_conditions.is_empty(),
        boundaries: !model.boundaries.is_empty(),
        connectors: !model.connectors.is_empty(),
        interfaces: !model.interfaces.is_empty(),
        loads: model
            .excitations
            .iter()
            .map(|action| Load {
                kind: match action {
                    ExcitationAction::Force(_)
                    | ExcitationAction::Traction(_)
                    | ExcitationAction::Pressure(_)
                    | ExcitationAction::BodyForce(_) => LoadKind::Mechanical,
                    ExcitationAction::TemperatureField(_) => LoadKind::Temperature,
                    _ => LoadKind::Other,
                },
                follower: action.excitation().kinematics == ExcitationKinematics::Follower,
                varying: varying(model.signals.iter(), &action.excitation().signal_id),
            })
            .collect(),
    })
}
