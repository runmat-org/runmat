//! What a thermal stress step reads: the temperature of a solved thermal state or of a
//! `temperature_field` load, against the stress-free temperature of the material.
//!
//! A study with thermal inputs whose stress steps have neither of the two, and whose bodies are
//! at the stress-free temperature, would report no thermal stress. It is refused here, where all
//! steps are known: a solve sees one step only. Every other step runs, and its result names the
//! inputs the solve did not use.

use std::collections::BTreeMap;

use runmat_analysis_core::{
    AnalysisConstraint, AnalysisModel, AnalysisProcedure, AuthoredBoundaryKind,
    AuthoredConstraintKind, AuthoredExcitationCase, AuthoredExcitationKind, AuthoredMaterialRef,
    BoundaryOperator, CoupledPhysicsFamily, ExcitationCaseSelection, HeatFlux, MaterialModel,
    PhysicsFamily, PrescribedValue, ProcedureStep, RealizedStudy, StateKind, StepObjectRef,
    Temperature, ThermalConstraintKind,
};
use runmat_meshing_core::SolverMeshArtifact;

use super::study::{assigned_materials, AdmissionIssue};
use crate::{
    diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity},
    excitation::{RealizedExcitationKind, RealizedExcitationTarget, RealizedExcitations},
    FeaThermoRegionTemperatureDelta,
};

pub const UNREAD_THERMAL_INPUT_CODE: &str = "fea.admission.unread_thermal_input";
pub const REFERENCE_TEMPERATURE_CODE: &str = "fea.admission.reference_temperature";
/// Code of the warning that a stress step does not use thermal inputs of its model.
pub const THERMAL_INPUT_NOT_USED_CODE: &str = "FEA_THERMAL_INPUT_NOT_USED";
/// Code of the warning that thermal strain starts from another temperature than the model's.
pub const THERMAL_STRAIN_REFERENCE_CODE: &str = "FEA_THERMAL_STRAIN_REFERENCE";

fn is_thermomechanical(step: &ProcedureStep) -> bool {
    step.family == PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical)
}

fn reads_thermal_state(step: &ProcedureStep) -> bool {
    step.state_inputs
        .iter()
        .any(|input| input.required_kind == StateKind::Thermal)
}

/// A thermomechanical step without a solved thermal state takes temperatures from
/// `temperature_field` loads only.
fn reads_only_temperature_fields(step: &ProcedureStep) -> bool {
    is_thermomechanical(step) && !reads_thermal_state(step)
}

fn unread(step: &ProcedureStep, items: &[String]) -> Option<String> {
    let procedure = match step.procedure {
        AnalysisProcedure::Nonlinear => "nonlinear",
        AnalysisProcedure::TransientResponse => "transient",
        _ => "steady",
    };
    (!items.is_empty()).then(|| {
        format!(
            "analysis `{}` (thermomechanical {procedure}) does not read {}, so no thermal stress would come from {}",
            step.step_id.as_str(),
            items.join(", "),
            if items.len() == 1 { "it" } else { "them" }
        )
    })
}

/// A temperature causes no stress in a material that doesn't expand.
fn expands(material: &MaterialModel) -> bool {
    material
        .thermal
        .as_ref()
        .is_none_or(|thermal| thermal.expansion_coefficient_per_k.canonical_value() != 0.0)
}

/// Whether bodies at the reference temperature of the model have no thermal strain: every
/// expanding material starts from that temperature.
fn stress_free_at<'a>(
    reference_k: f64,
    mut materials: impl Iterator<Item = &'a MaterialModel>,
) -> bool {
    materials.all(|material| {
        !expands(material)
            || material.thermal.as_ref().is_none_or(|thermal| {
                same_temperature(
                    thermal.reference_temperature_k.canonical_value(),
                    reference_k,
                )
            })
    })
}

/// A thermal constraint or boundary, as far as it decides whether leaving it out changes a
/// temperature.
enum ThermalInput<'a> {
    HeatFlux(&'a PrescribedValue<HeatFlux>),
    /// A face held at a temperature, or exchanging heat with surroundings at one.
    Towards(&'a PrescribedValue<Temperature>),
    /// Faces with equal temperatures.
    Joined,
    Other,
}

impl ThermalInput<'_> {
    /// Whether bodies that all have `temperature_k` stay there with this input: no heat flows.
    fn changes_nothing(&self, temperature_k: Option<f64>) -> bool {
        match self {
            Self::HeatFlux(PrescribedValue::Constant(value)) => value.canonical_value() == 0.0,
            Self::Towards(PrescribedValue::Constant(value)) => temperature_k
                .is_some_and(|held_k| same_temperature(held_k, value.canonical_value())),
            Self::Joined => temperature_k.is_some(),
            Self::HeatFlux(PrescribedValue::Signal(_))
            | Self::Towards(PrescribedValue::Signal(_))
            | Self::Other => false,
        }
    }
}

/// The active thermal constraints and boundaries of a compiled model that `step` drops although
/// they would change a temperature. `temperature_k` is the one all bodies have, if there is one.
fn unread_inputs(
    model: &AnalysisModel,
    step: &ProcedureStep,
    temperature_k: Option<f64>,
) -> Vec<String> {
    let constraints = model.constraints.iter().filter_map(|constraint| {
        let AnalysisConstraint::Thermal(thermal) = constraint else {
            return None;
        };
        let input = match &thermal.kind {
            ThermalConstraintKind::Prescribed { value, .. } => ThermalInput::Towards(value),
            ThermalConstraintKind::Periodic(_) | ThermalConstraintKind::Tie(_) => {
                ThermalInput::Joined
            }
            ThermalConstraintKind::AffineJump { .. } => ThermalInput::Other,
        };
        let id = &thermal.constraint_id;
        (!input.changes_nothing(temperature_k)
            && step.object_is_active(&StepObjectRef::Constraint(id.clone())))
        .then(|| format!("thermal constraint `{id}`"))
    });
    let boundaries = model.boundaries.iter().filter_map(|boundary| {
        let input = match &boundary.operator {
            BoundaryOperator::ThermalHeatFlux { value } => ThermalInput::HeatFlux(value),
            BoundaryOperator::ThermalConvection {
                ambient_temperature,
                ..
            }
            | BoundaryOperator::ThermalRadiation {
                ambient_temperature,
                ..
            } => ThermalInput::Towards(ambient_temperature),
            _ => return None,
        };
        (!input.changes_nothing(temperature_k)
            && step.object_is_active(&StepObjectRef::Boundary(boundary.boundary_id.clone())))
        .then(|| format!("thermal boundary `{}`", boundary.boundary_id))
    });
    constraints.chain(boundaries).collect()
}

/// The temperatures `temperature_field` loads give the bodies of one step.
struct PrescribedTemperatures {
    fields: Vec<String>,
    /// Whether an element has no field. It is at the reference temperature of the model.
    partial: bool,
    /// The one temperature every body has, if there is one.
    uniform_k: Option<f64>,
}

impl PrescribedTemperatures {
    fn of(
        excitations: &RealizedExcitations,
        reference_k: f64,
        mesh: Option<&SolverMeshArtifact>,
    ) -> Self {
        let (mut fields, mut temperatures_k) = (Vec::new(), Vec::new());
        let (mut whole_model, mut regions) = (false, Vec::new());
        for excitation in excitations.iter() {
            let RealizedExcitationKind::TemperatureField(value) = &excitation.kind else {
                continue;
            };
            fields.push(format!("`{}`", excitation.excitation_id.0));
            temperatures_k.push(value.real);
            match &excitation.target {
                RealizedExcitationTarget::Region(target) => {
                    regions.push(FeaThermoRegionTemperatureDelta {
                        target: target.clone(),
                        temperature_delta_k: value.real - reference_k,
                    })
                }
                _ => whole_model = true,
            }
        }
        // The assembly gives an element the temperature of the field that contains it.
        let partial = !whole_model
            && mesh.map_or(regions.is_empty(), |mesh| {
                mesh.topology.volume_elements.iter().any(|element| {
                    !regions.iter().any(|region| {
                        region.contains_element(&element.region_id, &element.provenance)
                    })
                })
            });
        if partial {
            temperatures_k.push(reference_k);
        }
        let uniform_k = temperatures_k.first().copied().filter(|&first_k| {
            temperatures_k
                .iter()
                .all(|&other_k| same_temperature(first_k, other_k))
        });
        Self {
            fields,
            partial,
            uniform_k,
        }
    }
}

/// What the thermal stress of a solved step does not use. The warnings change no result.
pub(crate) fn thermal_stress_warnings(
    model: &AnalysisModel,
    step: &ProcedureStep,
    excitations: &RealizedExcitations,
    mesh: Option<&SolverMeshArtifact>,
) -> Vec<FeaDiagnostic> {
    let Some(domain) = model
        .thermo_mechanical
        .as_ref()
        .filter(|_| is_thermomechanical(step))
    else {
        return Vec::new();
    };
    if !model.materials.iter().any(expands) {
        return Vec::new();
    }
    let reference_k = domain.reference_temperature.canonical_value();
    let prescribed = reads_only_temperature_fields(step)
        .then(|| PrescribedTemperatures::of(excitations, reference_k, mesh));
    let input = prescribed
        .as_ref()
        .and_then(|prescribed| unused_inputs(model, step, reference_k, prescribed))
        .map(|message| (THERMAL_INPUT_NOT_USED_CODE, message));
    let at_reference = prescribed.is_some_and(|prescribed| prescribed.partial);
    let strain = strain_reference(reference_k, at_reference, &model.materials)
        .map(|message| (THERMAL_STRAIN_REFERENCE_CODE, message));
    input
        .into_iter()
        .chain(strain)
        .map(|(code, message)| FeaDiagnostic {
            code: code.into(),
            severity: FeaDiagnosticSeverity::Warning,
            message,
        })
        .collect()
}

fn unused_inputs(
    model: &AnalysisModel,
    step: &ProcedureStep,
    reference_k: f64,
    prescribed: &PrescribedTemperatures,
) -> Option<String> {
    let inputs = unread_inputs(model, step, prescribed.uniform_k);
    if inputs.is_empty() {
        return None;
    }
    let step = step.step_id.as_str();
    let named = listed(&inputs);
    let temperature = if prescribed.fields.is_empty() {
        format!("Analysis `{step}` has no `temperature_field`, so its bodies are at the model's {}. It doesn't use {named}", kelvin(reference_k))
    } else {
        let mut sources = prescribed.fields.clone();
        if prescribed.partial {
            sources.push("the model's `reference_temperature`".into());
        }
        format!(
            "Analysis `{step}` takes its temperature from {} and doesn't use {named}",
            listed(&sources)
        )
    };
    let them = if inputs.len() == 1 { "it" } else { "them" };
    Some(format!(
        "{temperature}. To use {them}, solve the temperature in a thermal step first."
    ))
}

/// Thermal strain starts from the stress-free temperature of each material, whatever the
/// model's value is. Materials without thermal expansion have no thermal strain.
fn strain_reference(
    model_reference_k: f64,
    at_reference: bool,
    materials: &[MaterialModel],
) -> Option<String> {
    let differing = materials
        .iter()
        .filter(|material| expands(material))
        .filter_map(|material| {
            let reference_k = material
                .thermal
                .as_ref()?
                .reference_temperature_k
                .canonical_value();
            (!same_temperature(reference_k, model_reference_k)).then(|| {
                format!(
                    "Thermal strain in `{}` starts from the material's `reference_temperature = {}`. ",
                    material_name(material, materials),
                    kelvin(reference_k)
                )
            })
        })
        .collect::<String>();
    let model = kelvin(model_reference_k);
    (!differing.is_empty()).then(|| {
        if at_reference {
            format!("{differing}The model's {model} is the temperature of bodies without a `temperature_field`.")
        } else {
            format!("{differing}The model's {model} isn't used.")
        }
    })
}

/// The name in the material's declaration, with its module where two materials share the name.
fn material_name<'a>(material: &'a MaterialModel, materials: &[MaterialModel]) -> &'a str {
    let id = material.material_id.as_str();
    let name = id.rsplit("::").next().unwrap_or(id);
    let shared = materials
        .iter()
        .filter(|other| other.material_id.as_str().rsplit("::").next() == Some(name))
        .count()
        > 1;
    if shared {
        id
    } else {
        name
    }
}

/// `a`, `a and b`, `a, b and c`.
fn listed(items: &[String]) -> String {
    match items {
        [first @ .., last] if !first.is_empty() => format!("{} and {last}", first.join(", ")),
        _ => items.concat(),
    }
}

/// Two authored temperatures are the same when they differ by unit conversion rounding only.
fn same_temperature(left_k: f64, right_k: f64) -> bool {
    (left_k - right_k).abs() <= 1.0e-12 * left_k.abs().max(right_k.abs())
}

fn kelvin(value: f64) -> String {
    format!("{} K", (value * 1.0e9).round() / 1.0e9)
}

pub(super) fn selects(step: &ProcedureStep, case: &AuthoredExcitationCase) -> bool {
    match &step.excitation_case_selection {
        ExcitationCaseSelection::All => true,
        ExcitationCaseSelection::Only(selected) => selected.iter().any(|id| id.0 == case.case_id),
    }
}

/// The load cases `step` applies, sorted by the step of the solved route that takes them.
#[derive(Default)]
struct RouteCases {
    heat: Vec<String>,
    mechanical: Vec<String>,
    mixed: Vec<String>,
}

impl RouteCases {
    fn of(realized: &RealizedStudy, step: &ProcedureStep) -> Self {
        let models = || std::iter::once(&realized.model).chain(&realized.included_models);
        let mut sorted = Self::default();
        for case in models().flat_map(|model| &model.excitation_cases) {
            if !selects(step, case) {
                continue;
            }
            let (mut heat, mut mechanical) = (false, false);
            for excitation in models()
                .flat_map(|model| &model.excitations)
                .filter(|excitation| case.excitation_ids.contains(&excitation.excitation_id))
            {
                match excitation.kind {
                    AuthoredExcitationKind::HeatGeneration
                    | AuthoredExcitationKind::HeatFlux
                    | AuthoredExcitationKind::AmbientTemperature => heat = true,
                    _ => mechanical = true,
                }
            }
            let id = case.case_id.clone();
            match (heat, mechanical) {
                (true, true) => sorted.mixed.push(format!("`{id}`")),
                (true, false) => sorted.heat.push(id),
                (false, _) => sorted.mechanical.push(id),
            }
        }
        sorted
    }
}

/// The option that selects `ids`, for a model that has load cases.
fn selection(realized: &RealizedStudy, ids: &[String]) -> Option<String> {
    std::iter::once(&realized.model)
        .chain(&realized.included_models)
        .any(|model| !model.excitation_cases.is_empty())
        .then(|| format!("load_cases = [{}]", ids.join(", ")))
}

/// The step and the state of the first temperature the study solves.
fn solved_temperature(realized: &RealizedStudy) -> Option<(String, String)> {
    realized.sequence.steps.iter().find_map(|heat| {
        let state = heat
            .state_outputs
            .iter()
            .find(|state| state.kind == StateKind::Thermal)?;
        (heat.family == PhysicsFamily::Thermal).then(|| {
            (
                heat.step_id.as_str().to_string(),
                state.state_id.0.to_string(),
            )
        })
    })
}

/// The procedure for the mechanical loads of `step` alone. A structural step takes no heat load,
/// needs a load of its own and does not run beside a heat step, so it is named only where the
/// study needs no other change.
fn without_heat(realized: &RealizedStudy, step: &ProcedureStep, cases: &RouteCases) -> String {
    if matches!(
        step.procedure,
        AnalysisProcedure::Nonlinear | AnalysisProcedure::TransientResponse
    ) || cases.mechanical.is_empty()
        || !cases.mixed.is_empty()
        || solved_temperature(realized).is_some()
    {
        return String::new();
    }
    selection(realized, &cases.mechanical)
        .map(|selection| {
            format!(". To leave the heat out, use `structural static {{ {selection} }}`")
        })
        .unwrap_or_default()
}

/// The lines that solve the temperature and give it to `step`.
fn solved_route(realized: &RealizedStudy, step: &ProcedureStep, cases: &RouteCases) -> String {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    // A study that already solves the temperature only lacks the link to it.
    let solved = solved_temperature(realized);
    let mut route = String::new();
    if solved.is_none() {
        route.push_str(&format!(
            "add `analysis heat {{ thermal steady {{{}}} retain warmed }}`, and ",
            selection(realized, &cases.heat)
                .map(|selection| format!(" {selection} "))
                .unwrap_or_default()
        ));
    }
    let (heat, state) = solved.unwrap_or_else(|| ("heat".into(), "warmed".into()));
    route.push_str(&format!(
        "write `analysis {} after analysis.{heat} {{ thermomechanical preload {{ temperature = analysis.{heat}.state.{state}{} }} }}`",
        step.step_id.as_str(),
        selection(realized, &cases.mechanical)
            .map(|selection| format!("; {selection}"))
            .unwrap_or_default()
    ));
    if !cases.mixed.is_empty() {
        route.push_str(&format!(
            ". Split {} first: the heat step takes heat loads, the preload takes mechanical loads, and neither takes a `temperature_field`",
            cases.mixed.join(", ")
        ));
    }
    let missing = [
        ("thermal", models().all(|model| model.thermal.is_none())),
        (
            "thermomechanical",
            models().all(|model| model.thermo_mechanical.is_none()),
        ),
    ]
    .iter()
    .filter(|(_, missing)| *missing)
    .map(|(block, _)| format!("`{block} {{ reference_temperature = <temperature> }}`"))
    .collect::<Vec<_>>();
    if !missing.is_empty() {
        route.push_str(&format!(". The model also needs {}", missing.join(" and ")));
    }
    route
}

/// Whether a load case of `step` applies a `temperature_field`.
fn has_temperature_field(realized: &RealizedStudy, step: &ProcedureStep) -> bool {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    models()
        .flat_map(|model| &model.excitations)
        .filter(|excitation| excitation.kind == AuthoredExcitationKind::TemperatureField)
        .any(|field| {
            models()
                .flat_map(|model| &model.excitation_cases)
                .filter(|case| selects(step, case))
                .any(|case| case.excitation_ids.contains(&field.excitation_id))
        })
}

fn admit_thermal_inputs(
    realized: &RealizedStudy,
    step: &ProcedureStep,
    issues: &mut Vec<AdmissionIssue>,
) {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    // Without a field every body is at the reference temperature of the model.
    let temperature_k = models()
        .find_map(|model| model.thermo_mechanical.as_ref())
        .map(|domain| domain.reference_temperature.canonical_value());
    let constraints = models()
        .flat_map(|model| &model.constraints)
        .filter_map(|constraint| {
            let input = match &constraint.kind {
                AuthoredConstraintKind::ThermalTemperature { value, .. } => {
                    ThermalInput::Towards(value)
                }
                AuthoredConstraintKind::ThermalPeriodic(_)
                | AuthoredConstraintKind::ThermalTie(_) => ThermalInput::Joined,
                AuthoredConstraintKind::ThermalAffineJump(_) => ThermalInput::Other,
                _ => return None,
            };
            let id = &constraint.constraint_id;
            (!input.changes_nothing(temperature_k)
                && step.object_is_active(&StepObjectRef::Constraint(id.clone())))
            .then(|| format!("thermal constraint `{id}`"))
        });
    let boundaries = models()
        .flat_map(|model| &model.boundaries)
        .filter_map(|boundary| {
            let input = match &boundary.kind {
                AuthoredBoundaryKind::ThermalHeatFlux { value } => ThermalInput::HeatFlux(value),
                AuthoredBoundaryKind::ThermalConvection {
                    ambient_temperature,
                    ..
                }
                | AuthoredBoundaryKind::ThermalRadiation {
                    ambient_temperature,
                    ..
                } => ThermalInput::Towards(ambient_temperature),
                _ => return None,
            };
            let id = &boundary.boundary_id;
            (!input.changes_nothing(temperature_k)
                && step.object_is_active(&StepObjectRef::Boundary(id.clone())))
            .then(|| format!("thermal boundary `{id}`"))
        });
    let items = constraints.chain(boundaries).collect::<Vec<_>>();
    let Some(unread) = unread(step, &items) else {
        return;
    };
    let cases = RouteCases::of(realized, step);
    let route = solved_route(realized, step, &cases);
    let message = format!("{unread}. Solve the temperature first: {route}. For a known uniform temperature, use a `temperature_field` load instead{}", without_heat(realized, step, &cases));
    issues.push(AdmissionIssue {
        code: UNREAD_THERMAL_INPUT_CODE,
        pending: None,
        message,
    });
}

pub(super) fn admit_thermal_stress(
    realized: &RealizedStudy,
    materials: &BTreeMap<AuthoredMaterialRef, MaterialModel>,
    issues: &mut Vec<AdmissionIssue>,
) {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    let steps = &realized.sequence.steps;
    let assigned = assigned_materials(realized);
    let materials = || {
        assigned
            .iter()
            .filter_map(|reference| materials.get(*reference))
    };
    let any_expands = materials().count() < assigned.len() || materials().any(expands);
    let stress_free = models()
        .find_map(|model| model.thermo_mechanical.as_ref())
        .is_none_or(|domain| {
            stress_free_at(domain.reference_temperature.canonical_value(), materials())
        });
    let has_temperature = steps
        .iter()
        .any(|step| is_thermomechanical(step) && has_temperature_field(realized, step));
    if any_expands && stress_free && !has_temperature {
        for step in steps
            .iter()
            .filter(|step| reads_only_temperature_fields(step))
        {
            admit_thermal_inputs(realized, step, issues);
        }
    }
    let blocks = models()
        .find_map(|model| model.thermal.as_ref())
        .zip(models().find_map(|model| model.thermo_mechanical.as_ref()))
        .map(|(thermal, thermomechanical)| {
            [
                thermal.reference_temperature.canonical_value(),
                thermomechanical.reference_temperature.canonical_value(),
            ]
        });
    if let Some([thermal_k, thermomechanical_k]) = blocks.filter(|[thermal_k, stress_k]| {
        thermal_k != stress_k
            && steps
                .iter()
                .any(|step| is_thermomechanical(step) && reads_thermal_state(step))
    }) {
        issues.push(AdmissionIssue {
            code: REFERENCE_TEMPERATURE_CODE,
            pending: None,
            message: different_blocks(thermal_k, thermomechanical_k),
        });
    }
}

/// A preload takes the solved temperature only from a heat step with its own reference.
pub(crate) fn different_blocks(thermal_k: f64, thermomechanical_k: f64) -> String {
    format!(
        "the model has `thermal {{ reference_temperature = {} K }}` and `thermomechanical {{ reference_temperature = {} K }}`; a stress step that reads a solved temperature needs the same value in both",
        thermal_k, thermomechanical_k
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{fixture_model, FixtureId};
    use runmat_analysis_core::SignalId;

    /// Only a constant value says that no heat flows: a signal can change.
    #[test]
    fn a_value_given_by_a_signal_can_change_a_temperature() {
        let signal = || SignalId("ambient".into());
        let warm = PrescribedValue::Constant(Temperature::new(293.15));
        assert!(ThermalInput::Towards(&warm).changes_nothing(Some(293.15)));
        assert!(!ThermalInput::Towards(&warm).changes_nothing(Some(313.15)));
        assert!(!ThermalInput::Towards(&warm).changes_nothing(None));
        assert!(!ThermalInput::Towards(&PrescribedValue::Signal(signal()))
            .changes_nothing(Some(293.15)));
        assert!(!ThermalInput::HeatFlux(&PrescribedValue::Signal(signal()))
            .changes_nothing(Some(293.15)));
    }

    #[test]
    fn a_material_is_named_with_its_module_only_when_the_name_is_shared() {
        let mut materials = fixture_model(FixtureId::ThermoMechanicalKickoff).materials;
        materials.truncate(3);
        for (material, id) in
            materials
                .iter_mut()
                .zip(["a.module::steel", "b.module::steel", "b.module::copper"])
        {
            material.material_id = id.into();
        }
        assert_eq!(materials.len(), 3);
        let names = |materials: &[MaterialModel]| {
            materials
                .iter()
                .map(|material| material_name(material, materials).to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(&materials),
            ["a.module::steel", "b.module::steel", "copper"]
        );
        assert_eq!(names(&materials[1..]), ["steel", "copper"]);
    }
}
