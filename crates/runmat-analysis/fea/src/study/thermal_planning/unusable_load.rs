//! What to write when a thermal step's load cases hold a load the step can't use.
use crate::excitation::{RealizedExcitation, RealizedExcitationKind};

/// The case of a model that declares loads and no `load_case`; a study can't name it.
const UNDECLARED_CASE: &str = "load_case.default";

#[derive(Default)]
struct Case<'a> {
    id: &'a str,
    usable: Vec<&'a str>,
    unusable: Vec<&'a str>,
}

fn thermal_steps_read(kind: &RealizedExcitationKind) -> bool {
    matches!(
        kind,
        RealizedExcitationKind::HeatGeneration(_)
            | RealizedExcitationKind::HeatGenerationField(_)
            | RealizedExcitationKind::HeatFlux(_)
            | RealizedExcitationKind::TemperatureField(_)
            | RealizedExcitationKind::AmbientTemperature(_)
    )
}

/// Names the step and the load as the study writes them, and the line that lets the step run.
pub(super) fn message<'a>(
    step: &str,
    load: &RealizedExcitation,
    active: impl Iterator<Item = &'a RealizedExcitation>,
) -> String {
    let mut cases: Vec<Case<'a>> = Vec::new();
    for action in active {
        for case_id in &action.case_ids {
            let index = cases
                .iter()
                .position(|case| case.id == case_id.0)
                .unwrap_or_else(|| {
                    cases.push(Case {
                        id: &case_id.0,
                        ..Case::default()
                    });
                    cases.len() - 1
                });
            let loads = if thermal_steps_read(&action.kind) {
                &mut cases[index].usable
            } else {
                &mut cases[index].unusable
            };
            loads.push(&action.excitation_id.0);
        }
    }
    let reason = format!(
        "The step `{step}` can't use the load `{}`.",
        written_name(&load.excitation_id.0)
    );
    let listed = |cases: Vec<&str>| format!("load_cases = [{}]", cases.join(", "));
    let whole = cases
        .iter()
        .filter(|case| case.unusable.is_empty())
        .map(|case| case.id)
        .collect::<Vec<_>>();
    let Some(mixed) = cases
        .iter()
        .find(|case| !case.usable.is_empty() && !case.unusable.is_empty())
    else {
        return if whole.is_empty() {
            format!("{reason} If it needs no loads, write `load_cases = []` in this step.")
        } else {
            format!(
                "{reason} List the load cases for this step: `{}`",
                listed(whole)
            )
        };
    };
    let name = mixed.id.trim_start_matches("load_case.");
    let include = |loads: &[&str]| {
        loads
            .iter()
            .map(|load| format!("include {load}"))
            .collect::<Vec<_>>()
            .join("; ")
    };
    let heat = format!("load_case.{name}_heat");
    let split = format!(
        "`load_case {name}_heat {{ {} }}` and `load_case {name}_other {{ {} }}`",
        include(&mixed.usable),
        include(&mixed.unusable)
    );
    let selection = listed(whole.into_iter().chain([heat.as_str()]).collect());
    if mixed.id == UNDECLARED_CASE {
        format!("{reason} The model has no load cases, so every step applies every load. Add {split} to the model, then write `{selection}` in this step.")
    } else {
        format!("{reason} The load case `{name}` also holds loads the step can use. Replace it in the model with {split}, then write `{selection}` in this step.")
    }
}

fn written_name(id: &str) -> &str {
    id.split_once('.').map_or(id, |(_, name)| name)
}
