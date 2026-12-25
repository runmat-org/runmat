//! What to write instead of a stress step that would ignore the heat of its study. Each piece of
//! advice runs as written: a sentence is left out where its lines would stop.

use runmat_analysis_core::{
    AnalysisProcedure, AuthoredExcitation, AuthoredExcitationKind, PhysicsFamily, PrescribedValue,
    ProcedureStep, RealizedStudy, StateKind,
};

use super::thermal_stress::{kelvin, listed, selects, ThermalInput};

/// The load cases `step` applies, sorted by the step of the solved route that takes them. A case
/// with heat and mechanical loads counts as the two cases it has to be split into.
#[derive(Default)]
struct RouteCases {
    heat: Vec<String>,
    mechanical: Vec<String>,
    /// How to split the mixed cases.
    splits: Vec<String>,
}

impl RouteCases {
    fn of(realized: &RealizedStudy, step: &ProcedureStep) -> Self {
        let models = || std::iter::once(&realized.model).chain(&realized.included_models);
        let mut sorted = Self::default();
        for case in models().flat_map(|model| &model.excitation_cases) {
            if !selects(step, case) {
                continue;
            }
            let (heat, mechanical) = models()
                .flat_map(|model| &model.excitations)
                .filter(|excitation| case.excitation_ids.contains(&excitation.excitation_id))
                .partition::<Vec<_>, _>(|excitation| {
                    matches!(
                        excitation.kind,
                        AuthoredExcitationKind::HeatGeneration
                            | AuthoredExcitationKind::HeatFlux
                            | AuthoredExcitationKind::AmbientTemperature
                    )
                });
            let id = &case.case_id;
            if heat.is_empty() {
                sorted.mechanical.push(id.clone());
            } else if mechanical.is_empty() {
                sorted.heat.push(id.clone());
            } else {
                let name = id.strip_prefix("load_case.").unwrap_or(id);
                let case = |kind: &str, loads: &[&AuthoredExcitation]| {
                    let includes = loads
                        .iter()
                        .map(|load| format!("include {}", load.excitation_id))
                        .collect::<Vec<_>>();
                    format!("`load_case {name}_{kind} {{ {} }}`", includes.join("; "))
                };
                let instead = if id == DEFAULT_CASE {
                    String::new()
                } else {
                    format!(" instead of `{id}`")
                };
                sorted.splits.push(format!(
                    "{} and {}{instead}",
                    case("heat", &heat),
                    case("mechanical", &mechanical)
                ));
                sorted.heat.push(format!("load_case.{name}_heat"));
                sorted
                    .mechanical
                    .push(format!("load_case.{name}_mechanical"));
            }
        }
        sorted
    }
}

/// The case of loads that no `load_case` includes.
const DEFAULT_CASE: &str = "load_case.default";

/// The option that selects `ids`, for a model that has load cases.
fn selection(realized: &RealizedStudy, ids: &[String]) -> Option<String> {
    std::iter::once(&realized.model)
        .chain(&realized.included_models)
        .any(|model| !model.excitation_cases.is_empty())
        .then(|| format!("load_cases = [{}]", ids.join(", ")))
}

/// The first step that solves a temperature, and the name of its state.
pub(super) fn solved_temperature(realized: &RealizedStudy) -> Option<(&ProcedureStep, &str)> {
    realized.sequence.steps.iter().find_map(|heat| {
        let state = heat
            .state_outputs
            .iter()
            .find(|state| state.kind == StateKind::Thermal)?;
        (heat.family == PhysicsFamily::Thermal).then_some((heat, state.state_id.0.as_str()))
    })
}

/// What a steady heat solve of the thermal inputs gives.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum SteadyHeat {
    /// Every input that has a temperature has this one, and one of them is radiation. The solve
    /// has no heat flow to converge against, and the bodies reach this temperature.
    Uniform(f64),
    /// Heat flux only: no steady temperature exists.
    Unbounded,
    Solvable,
}

impl SteadyHeat {
    pub(super) fn of(inputs: &[(ThermalInput<'_>, bool)]) -> Self {
        let towards = inputs
            .iter()
            .filter_map(|(input, _)| match input {
                ThermalInput::Towards(value) => Some(*value),
                _ => None,
            })
            .collect::<Vec<_>>();
        let other = inputs
            .iter()
            .any(|(input, _)| matches!(input, ThermalInput::Other));
        let Some(first) = towards.first() else {
            return if other {
                Self::Solvable
            } else {
                Self::Unbounded
            };
        };
        let PrescribedValue::Constant(first) = first else {
            return Self::Solvable;
        };
        let first_k = first.canonical_value();
        // At this temperature every input leaves the bodies as they are.
        let uniform = inputs
            .iter()
            .all(|(input, _)| input.changes_nothing(Some(first_k)));
        if uniform && inputs.iter().any(|(_, radiation)| *radiation) {
            Self::Uniform(first_k)
        } else {
            Self::Solvable
        }
    }
}

/// What to write instead of `step`, one line for each thing its author can want. A view that
/// drops the line breaks still shows whole sentences.
pub(super) fn advice(
    realized: &RealizedStudy,
    step: &ProcedureStep,
    heat: SteadyHeat,
    stress_free_k: Option<f64>,
) -> String {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    let cases = RouteCases::of(realized, step);
    let solved = solved_temperature(realized);
    let steady = !matches!(
        step.procedure,
        AnalysisProcedure::Nonlinear | AnalysisProcedure::TransientResponse
    );
    let id = step.step_id.as_str();
    let mut lines = Vec::new();
    if !cases.splits.is_empty() {
        lines.push(format!(
            "First split the loads, because a heat step takes heat loads only and a stress step takes mechanical loads only: in the model, write {}.",
            cases.splits.join(", and ")
        ));
    }
    let uniform_k = match heat {
        SteadyHeat::Uniform(kelvin) if steady && solved.is_none() && cases.heat.is_empty() => {
            Some(kelvin)
        }
        _ => None,
    };
    if uniform_k.is_none() {
        let mut sentences = solved_route(realized, step, &cases, stress_free_k);
        if solved.is_none() && heat == SteadyHeat::Unbounded {
            sentences.push("The model also needs a held temperature, convection or radiation, because with heat loads alone the temperature never becomes steady".into());
        }
        if !steady {
            sentences.push("The stress step after a heat step is linear and steady".into());
        }
        if realized
            .sequence
            .steps
            .iter()
            .filter(|step| step.family != PhysicsFamily::Thermal)
            .count()
            > 1
        {
            sentences.push("A study runs one stress step after a heat step, so give each stress step a study of its own".into());
        }
        lines.push(format!("To include the heat: {}.", sentences.join(". ")));
    }
    // A field and heat loads don't run in one step, and neither does a field beside a heat step.
    let no_cases = models().all(|model| model.excitation_cases.is_empty());
    if steady
        && solved.is_none()
        && cases.heat.is_empty()
        && (no_cases || !cases.mechanical.is_empty())
    {
        let intent = match uniform_k {
            Some(held_k) => format!(
                "To include the heat: give the bodies the {} that all these inputs have, and",
                kelvin(held_k)
            ),
            None => "If you know the temperature: keep the analysis, and".into(),
        };
        let value = uniform_k.map_or("<temperature>".into(), kelvin);
        let include = cases
            .mechanical
            .first()
            .filter(|case| *case != DEFAULT_CASE)
            .map(|case| format!(", and `include load.warm` to `{case}`"))
            .unwrap_or_default();
        lines.push(format!("{intent} add `load warm {{ temperature_field on <region> = {value} }}` for each body to the model{include}."));
    }
    // A structural step needs a load of its own and doesn't run beside a heat step.
    if steady && solved.is_none() && !cases.mechanical.is_empty() {
        if let Some(selection) = selection(realized, &cases.mechanical) {
            lines.push(format!("To leave the heat out: replace `analysis {id}` with `analysis {id} {{ structural static {{ {selection} }} }}`."));
        }
    }
    lines.join("\n")
}

/// The sentences that solve the temperature and give it to `step`.
fn solved_route(
    realized: &RealizedStudy,
    step: &ProcedureStep,
    cases: &RouteCases,
    stress_free_k: Option<f64>,
) -> Vec<String> {
    let models = || std::iter::once(&realized.model).chain(&realized.included_models);
    let id = step.step_id.as_str();
    let solved = solved_temperature(realized);
    let (heat, state) = solved.map_or(("heat", "warmed"), |(heat, state)| {
        (heat.step_id.as_str(), state)
    });
    let add = if solved.is_none() {
        format!(
            "add `analysis heat {{ thermal steady {{{}}} retain warmed }}`, and ",
            selection(realized, &cases.heat)
                .map(|selection| format!(" {selection} "))
                .unwrap_or_default()
        )
    } else {
        String::new()
    };
    let mut sentences = vec![format!(
        "{add}replace `analysis {id}` with `analysis {id} after analysis.{heat} {{ thermomechanical preload {{ temperature = analysis.{heat}.state.{state}{} }} }}`",
        selection(realized, &cases.mechanical)
            .map(|selection| format!("; {selection}"))
            .unwrap_or_default()
    )];
    if let Some((heat, _)) = solved {
        let own = RouteCases::of(realized, heat);
        if !own.mechanical.is_empty() {
            sentences.push(format!(
                "In `analysis {}`, write `load_cases = [{}]` inside the braces after `thermal`, because a heat step takes heat loads only",
                heat.step_id.as_str(),
                own.heat.join(", ")
            ));
        }
    }
    let thermal = models().find_map(|model| model.thermal.as_ref());
    let stress = models().find_map(|model| model.thermo_mechanical.as_ref());
    let missing = [
        ("thermal", thermal.is_none()),
        ("thermomechanical", stress.is_none()),
    ]
    .into_iter()
    .filter(|(_, missing)| *missing);
    // Both blocks need one value.
    let reference_k = thermal
        .map(|domain| domain.reference_temperature.canonical_value())
        .or(stress.map(|domain| domain.reference_temperature.canonical_value()))
        .or(stress_free_k);
    let value = reference_k.map_or("<temperature>".into(), kelvin);
    let blocks = missing
        .map(|(block, _)| format!("`{block} {{ reference_temperature = {value} }}`"))
        .collect::<Vec<_>>();
    if !blocks.is_empty() {
        let meaning = if reference_k.is_none() {
            ", with the temperature at which the parts have no thermal stress"
        } else {
            ""
        };
        sentences.push(format!("The model also needs {}{meaning}", listed(&blocks)));
    }
    sentences
}
