//! Structural analyses that one study can't run together, named with what works instead.
use std::collections::BTreeSet;

use runmat_analysis_core::{AnalysisSequence, ProcedureStep, ProcedureStepId, StateSource};

use super::study::{AdmissionIssue, PROCEDURE_GRAPH_CODE};
use crate::execution::{is_linear_static_step, StructuralStepKind, StructuralStudyShape};

/// The refusal of a sequence no structural solver runs, and the analysis it is reported at.
pub fn structural_chain_refusal(
    sequence: &AnalysisSequence,
) -> Option<(ProcedureStepId, AdmissionIssue)> {
    if StructuralStudyShape::of(sequence).is_some() {
        return None;
    }
    let steps = sequence.steps.iter().collect::<Vec<_>>();
    let (step, message) = separate_groups(&steps)
        .or_else(|| prestressed_modes(&steps))
        .or_else(|| shared_producer(&steps))
        .unwrap_or_else(|| {
            (
                steps[0],
                format!(
                    "{} can't run together in one study. A study runs one of these: static \
                     analyses; `structural modal` and one analysis that uses its modes; a preload \
                     and one of prestressed modes, buckling or prestressed harmonic; a preload \
                     with prestressed modes and prestressed harmonic together; and steady heat \
                     with its preload, alone or with prestressed modes, buckling or prestressed \
                     harmonic",
                    analyses(&steps)
                ),
            )
        });
    Some((
        step.step_id.clone(),
        AdmissionIssue {
            code: PROCEDURE_GRAPH_CODE,
            pending: None,
            message,
        },
    ))
}

/// Analyses that read no result of each other. Static analyses count as one group, because one
/// study runs any number of them.
fn separate_groups<'a>(steps: &[&'a ProcedureStep]) -> Option<(&'a ProcedureStep, String)> {
    let mut groups: Vec<Vec<&ProcedureStep>> = Vec::new();
    for step in steps {
        let (joined, mut rest): (Vec<_>, Vec<_>) = groups.into_iter().partition(|group| {
            group
                .iter()
                .any(|other| reads(step, other) || reads(other, step))
        });
        let mut group = joined.concat();
        group.push(step);
        rest.push(group);
        groups = rest;
    }
    let (fixed, mut groups): (Vec<_>, Vec<_>) = groups
        .into_iter()
        .partition(|group| group.iter().all(|step| is_linear_static_step(step)));
    if !fixed.is_empty() {
        groups.push(fixed.concat());
    }
    let place = |step: &ProcedureStep| steps.iter().position(|other| other.step_id == step.step_id);
    for group in &mut groups {
        group.sort_by_key(|step| place(step));
    }
    groups.sort_by_key(|group| place(group[0]));
    let [first, rest @ ..] = groups.as_slice() else {
        return None;
    };
    let second = rest.first()?;
    Some((
        second[0],
        format!(
            "{} can't run in the same study as {} yet. Write a study for each: {}. They can use the \
             same geometry, mesh and model",
            analyses(first),
            names(&rest.concat()),
            listed(
                groups
                    .iter()
                    .map(|group| format!("one with {}", names(group)))
                    .collect(),
                ","
            )
        ),
    ))
}

/// A response on the modes of a preloaded structure, other than `prestressed_harmonic`.
fn prestressed_modes<'a>(steps: &[&'a ProcedureStep]) -> Option<(&'a ProcedureStep, String)> {
    steps.iter().find_map(|step| {
        let kind = StructuralStepKind::of(step).filter(|kind| kind.reads_modes())?;
        let modes = steps.iter().find(|other| {
            reads(step, other)
                && StructuralStepKind::of(other) == Some(StructuralStepKind::PrestressedModal)
        })?;
        let preload = steps.iter().find(|other| reads(modes, other))?;
        let harmonic = if kind == StructuralStepKind::ModalFrequency {
            ". To include it, use `structural prestressed_harmonic`"
        } else {
            ""
        };
        Some((
            *step,
            format!(
                "{} can't use the modes of {} yet, because they include the preload {}. Take the \
                 modes from a `structural modal` analysis instead. The result then leaves out how the \
                 preload changes the stiffness{harmonic}",
                name(step),
                name(modes),
                name(preload)
            ),
        ))
    })
}

/// Several analyses that each read the result of one.
fn shared_producer<'a>(steps: &[&'a ProcedureStep]) -> Option<(&'a ProcedureStep, String)> {
    steps.iter().find_map(|producer| {
        let readers = steps
            .iter()
            .copied()
            .filter(|step| reads(step, producer))
            .collect::<Vec<_>>();
        // A harmonic analysis on prestressed modes reads the preload as well as the modes.
        let apart = readers
            .iter()
            .copied()
            .filter(|step| !readers.iter().any(|other| reads(step, other)))
            .collect::<Vec<_>>();
        let [_, second, ..] = apart.as_slice() else {
            return None;
        };
        let (all, each) = if apart.len() == 2 {
            ("both", "both")
        } else {
            ("all", "each")
        };
        Some((
            *second,
            format!(
                "{} {all} use the result of {}, and a study can run only one of them so far. Write \
                 a study for each and repeat {} in {each}",
                analyses(&apart),
                name(producer),
                names(&with_producers(producer, steps))
            ),
        ))
    })
}

fn with_producers<'a>(
    step: &'a ProcedureStep,
    steps: &[&'a ProcedureStep],
) -> Vec<&'a ProcedureStep> {
    let mut needed = BTreeSet::from([&step.step_id]);
    // Every producer precedes its reader, so one backward pass finds them all.
    for other in steps.iter().rev() {
        if steps
            .iter()
            .any(|reader| needed.contains(&reader.step_id) && reads(reader, other))
        {
            needed.insert(&other.step_id);
        }
    }
    steps
        .iter()
        .copied()
        .filter(|other| needed.contains(&other.step_id))
        .collect()
}

fn reads(step: &ProcedureStep, producer: &ProcedureStep) -> bool {
    step.state_inputs.iter().any(|input| {
        matches!(&input.source, StateSource::Upstream { producer_step, .. } if *producer_step == producer.step_id)
    })
}

fn name(step: &ProcedureStep) -> String {
    format!("`{}`", step.step_id.as_str())
}

fn names(steps: &[&ProcedureStep]) -> String {
    listed(steps.iter().map(|step| name(step)).collect(), " and")
}

fn analyses(steps: &[&ProcedureStep]) -> String {
    let noun = if steps.len() == 1 {
        "Analysis"
    } else {
        "Analyses"
    };
    format!("{noun} {}", names(steps))
}

fn listed(mut parts: Vec<String>, last: &str) -> String {
    match parts.pop() {
        Some(end) if !parts.is_empty() => format!("{}{last} {end}", parts.join(", ")),
        end => end.unwrap_or_default(),
    }
}

#[cfg(test)]
#[path = "structural_chain/tests.rs"]
pub(super) mod tests;
