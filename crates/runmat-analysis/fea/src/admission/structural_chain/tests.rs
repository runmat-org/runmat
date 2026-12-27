use runmat_analysis_core::{
    AnalysisSequence, ProcedureStep, RandomExcitationId, ReferenceStatePolicy, ResponseSpectrumId,
    SequenceDependency, SequenceDependencyReason, SolutionSpace, StateSource, StateTransition,
    StateTransitionMethod, StructuralRandomResponseSettings, TopologyTransitionPolicy,
    TransitionId,
};

use super::structural_chain_refusal;

const STIFFNESS: &str = "geometric_stiffness";
const MODES: &str = "modal_basis";

fn heat() -> ProcedureStep {
    ProcedureStep::thermal_steady("heat")
}
fn hold() -> ProcedureStep {
    ProcedureStep::structural_static("hold")
}
fn clamp() -> ProcedureStep {
    ProcedureStep::structural_preload("clamp")
}
fn warm(id: &str) -> ProcedureStep {
    let state = heat().state_outputs[0].state_id.0.clone();
    ProcedureStep::thermomechanical_preload(id, "heat", state)
}
fn modes(id: &str) -> ProcedureStep {
    ProcedureStep::structural_modal(id)
}
fn stiffened(preload: &str) -> ProcedureStep {
    ProcedureStep::structural_prestressed_modal("modes", preload, STIFFNESS)
}
fn buckling(preload: &str) -> ProcedureStep {
    ProcedureStep::structural_buckling("buckle", preload, STIFFNESS)
}
fn shock(id: &str) -> ProcedureStep {
    ProcedureStep::structural_modal_response_spectrum(
        id,
        vec![ResponseSpectrumId("spectrum".into())],
        "modes",
        MODES,
    )
}
fn vibration() -> ProcedureStep {
    ProcedureStep::structural_random_response(
        "vibration",
        RandomExcitationId("excitation".into()),
        StructuralRandomResponseSettings {
            modal_damping_ratio: 0.03,
            minimum_cumulative_mass_ratio: 0.5,
        },
        "modes",
        MODES,
    )
}
fn sweep() -> ProcedureStep {
    ProcedureStep::structural_modal_harmonic("sweep", "modes", MODES)
}
fn ring() -> ProcedureStep {
    ProcedureStep::structural_modal_transient("ring", "modes", MODES)
}
fn stiffened_sweep(on_modes: bool, preload: &str) -> ProcedureStep {
    let mut step = ProcedureStep::structural_prestressed_harmonic("hum", preload, STIFFNESS);
    if on_modes {
        step.solution_space = SolutionSpace::ModalReduced;
        step.state_inputs.extend(sweep().state_inputs);
    }
    step
}

/// The sequence the compiler builds: each state input adds its dependency and its transition.
pub(in crate::admission) fn sequence(steps: Vec<ProcedureStep>) -> AnalysisSequence {
    let mut sequence = AnalysisSequence::from_steps("study", steps);
    sequence.dependencies.clear();
    for step in &sequence.steps {
        for input in &step.state_inputs {
            let StateSource::Upstream {
                producer_step,
                state_id,
            } = &input.source
            else {
                continue;
            };
            sequence.dependencies.push(SequenceDependency {
                predecessor: producer_step.clone(),
                successor: step.step_id.clone(),
                reason: SequenceDependencyReason::StateTransfer,
            });
            sequence.transitions.push(StateTransition {
                transition_id: TransitionId(format!(
                    "{}_to_{}",
                    producer_step.as_str(),
                    step.step_id.as_str()
                )),
                producer_step: producer_step.clone(),
                consumer_step: step.step_id.clone(),
                state_id: state_id.clone(),
                method: StateTransitionMethod::Reuse,
                topology: TopologyTransitionPolicy::RequireIdentical,
                reference: ReferenceStatePolicy::Preserve,
            });
        }
    }
    runmat_analysis_core::validate_analysis_sequence(&sequence).unwrap();
    sequence
}

fn refusal(steps: Vec<ProcedureStep>) -> Option<(String, String)> {
    structural_chain_refusal(&sequence(steps))
        .map(|(step, issue)| (step.as_str().to_string(), issue.message))
}

#[test]
fn every_sequence_a_solver_runs_is_accepted() {
    for steps in [
        vec![hold()],
        vec![hold(), ProcedureStep::structural_static("lift")],
        vec![hold(), clamp()],
        vec![clamp()],
        vec![modes("modes")],
        vec![ProcedureStep::structural_transient("drop")],
        vec![ProcedureStep::structural_harmonic("direct")],
        vec![modes("modes"), shock("shock")],
        vec![modes("modes"), vibration()],
        vec![modes("modes"), sweep()],
        vec![modes("modes"), ring()],
        vec![clamp(), stiffened("clamp")],
        vec![clamp(), buckling("clamp")],
        vec![clamp(), stiffened_sweep(false, "clamp")],
        vec![clamp(), stiffened("clamp"), stiffened_sweep(true, "clamp")],
        vec![heat(), warm("warm")],
        vec![heat(), warm("warm"), stiffened("warm")],
        vec![heat(), warm("warm"), buckling("warm")],
        vec![
            heat(),
            warm("warm"),
            stiffened("warm"),
            stiffened_sweep(true, "warm"),
        ],
    ] {
        let ids = steps.iter().map(|s| s.step_id.clone()).collect::<Vec<_>>();
        assert_eq!(refusal(steps), None, "{ids:?}");
    }
}

#[test]
fn analyses_that_share_no_result_are_sent_to_studies_of_their_own() {
    let apart = |steps, step: &str, together: &str, each: &str| {
        assert_eq!(
            refusal(steps),
            Some((
                step.to_string(),
                format!(
                    "{together} yet. Write a study for each: {each}. They can use the same geometry, mesh and model"
                )
            ))
        );
    };
    apart(
        vec![hold(), modes("modes"), shock("shock")],
        "modes",
        "Analysis `hold` can't run in the same study as `modes` and `shock`",
        "one with `hold`, one with `modes` and `shock`",
    );
    apart(
        vec![modes("modes"), vibration(), hold()],
        "hold",
        "Analyses `modes` and `vibration` can't run in the same study as `hold`",
        "one with `modes` and `vibration`, one with `hold`",
    );
    apart(
        vec![hold(), clamp(), buckling("clamp")],
        "clamp",
        "Analysis `hold` can't run in the same study as `clamp` and `buckle`",
        "one with `hold`, one with `clamp` and `buckle`",
    );
    apart(
        vec![heat(), warm("warm"), hold()],
        "hold",
        "Analyses `heat` and `warm` can't run in the same study as `hold`",
        "one with `heat` and `warm`, one with `hold`",
    );
    // Static analyses share a study, so they stay together.
    apart(
        vec![
            hold(),
            ProcedureStep::structural_harmonic("direct"),
            ProcedureStep::structural_static("lift"),
            ProcedureStep::structural_transient("drop"),
        ],
        "direct",
        "Analyses `hold` and `lift` can't run in the same study as `direct` and `drop`",
        "one with `hold` and `lift`, one with `direct`, one with `drop`",
    );
    apart(
        vec![modes("modes"), modes("other")],
        "other",
        "Analysis `modes` can't run in the same study as `other`",
        "one with `modes`, one with `other`",
    );
}

#[test]
fn several_analyses_on_one_result_are_sent_to_studies_that_repeat_it() {
    for (steps, step, message) in [
        (
            vec![modes("modes"), shock("shock"), vibration()],
            "vibration",
            "Analyses `shock` and `vibration` both use the result of `modes`, and a study can run \
             only one of them so far. Write a study for each and repeat `modes` in both",
        ),
        (
            vec![modes("modes"), shock("x"), shock("y"), shock("z")],
            "y",
            "Analyses `x`, `y` and `z` all use the result of `modes`, and a study can run only one \
             of them so far. Write a study for each and repeat `modes` in each",
        ),
        (
            vec![modes("modes"), sweep(), ring()],
            "ring",
            "Analyses `sweep` and `ring` both use the result of `modes`, and a study can run only \
             one of them so far. Write a study for each and repeat `modes` in both",
        ),
        (
            vec![clamp(), stiffened_sweep(false, "clamp"), buckling("clamp")],
            "buckle",
            "Analyses `hum` and `buckle` both use the result of `clamp`, and a study can run only \
             one of them so far. Write a study for each and repeat `clamp` in both",
        ),
        (
            vec![
                clamp(),
                stiffened("clamp"),
                stiffened_sweep(true, "clamp"),
                buckling("clamp"),
            ],
            "buckle",
            "Analyses `modes` and `buckle` both use the result of `clamp`, and a study can run only \
             one of them so far. Write a study for each and repeat `clamp` in both",
        ),
        (
            vec![heat(), warm("warm"), stiffened("warm"), buckling("warm")],
            "buckle",
            "Analyses `modes` and `buckle` both use the result of `warm`, and a study can run only \
             one of them so far. Write a study for each and repeat `heat` and `warm` in both",
        ),
        (
            vec![heat(), warm("warm"), warm("hot")],
            "hot",
            "Analyses `warm` and `hot` both use the result of `heat`, and a study can run only one \
             of them so far. Write a study for each and repeat `heat` in both",
        ),
    ] {
        assert_eq!(refusal(steps), Some((step.into(), message.into())));
    }
}

#[test]
fn a_response_on_prestressed_modes_names_the_modes_it_can_use() {
    let text = |step: &str, preload: &str| {
        format!(
            "`{step}` can't use the modes of `modes` yet, because they include the preload \
             `{preload}`. Take the modes from a `structural modal` analysis instead. The result \
             then leaves out how the preload changes the stiffness"
        )
    };
    for response in [shock("shock"), vibration(), ring()] {
        let step = response.step_id.as_str().to_string();
        assert_eq!(
            refusal(vec![clamp(), stiffened("clamp"), response.clone()]),
            Some((step.clone(), text(&step, "clamp")))
        );
        assert_eq!(
            refusal(vec![heat(), warm("warm"), stiffened("warm"), response]),
            Some((step.clone(), text(&step, "warm")))
        );
    }
    assert_eq!(
        refusal(vec![clamp(), stiffened("clamp"), sweep()]),
        Some((
            "sweep".into(),
            text("sweep", "clamp") + ". To include it, use `structural prestressed_harmonic`"
        ))
    );
}

#[test]
fn a_harmonic_on_the_modes_of_another_preload_names_the_sequences_that_run() {
    let other = ProcedureStep::structural_preload("other");
    assert_eq!(
        refusal(vec![other, clamp(), stiffened("other"), stiffened_sweep(true, "clamp")]),
        Some((
            "other".into(),
            "Analyses `other`, `clamp`, `modes` and `hum` can't run together in one study. A study \
             runs one of these: static analyses; `structural modal` and one analysis that uses its \
             modes; a preload and one of prestressed modes, buckling or prestressed harmonic; a \
             preload with prestressed modes and prestressed harmonic together; and steady heat \
             with its preload, alone or with prestressed modes, buckling or prestressed harmonic"
                .into()
        ))
    );
}
