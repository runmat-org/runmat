use super::*;

fn event(phase: FeaProgressPhase, status: FeaProgressStatus) -> FeaProgressEvent {
    FeaProgressEvent {
        operation: "fea.solve".into(),
        phase,
        status,
        message: String::new(),
        current: None,
        total: None,
        fraction: None,
        metadata: Default::default(),
        solver: None,
    }
}

fn advanced() -> FeaProgressEvent {
    event(FeaProgressPhase::Solve, FeaProgressStatus::Advanced)
}

fn solved() -> FeaProgressEvent {
    event(FeaProgressPhase::Solve, FeaProgressStatus::Completed)
}

fn flow(step: u64) -> FeaProgressEvent {
    let mut event = advanced();
    event.operation = FLOW_OPERATION.into();
    event.message = format!("Flow step {step}");
    event.current = Some(step);
    event
        .metadata
        .insert(HOST_LOG_METADATA.into(), "true".into());
    event
}

fn heartbeat_of(mut event: FeaProgressEvent) -> FeaProgressEvent {
    event
        .metadata
        .insert(HEARTBEAT_METADATA.into(), "true".into());
    event
}

/// A linear solve inside a flow step repeats the flow line without the log mark.
fn linear_solve_in(step: u64) -> FeaProgressEvent {
    let mut event = flow(step);
    event.metadata.clear();
    event
}

fn counted(operation: &str, step: u64, total: u64) -> FeaProgressEvent {
    let mut event = advanced();
    event.operation = operation.into();
    event.current = Some(step);
    event.total = Some(total);
    event
}

/// Each line with the second it was shown, for events at the given seconds.
fn shown(over_time: bool, events: Vec<(u64, FeaProgressEvent)>) -> Vec<(u64, String)> {
    let start = Instant::now();
    let mut lines = SolveLines::new(over_time);
    events
        .iter()
        .flat_map(|(second, event)| {
            lines
                .observe(event, start + Duration::from_secs(*second))
                .into_iter()
                .map(|line| (*second, line))
        })
        .collect()
}

fn expected(lines: &[(u64, &str)]) -> Vec<(u64, String)> {
    lines
        .iter()
        .map(|(second, line)| (*second, line.to_string()))
        .collect()
}

#[test]
fn a_flow_solve_shows_a_line_every_thirty_seconds_and_its_last_one() {
    let mut events = (1..=13)
        .map(|step| (step * 5, flow(step)))
        .collect::<Vec<_>>();
    events.push((66, linear_solve_in(13)));
    events.push((67, solved()));
    assert_eq!(
        shown(false, events),
        expected(&[
            (5, "Flow step 1"),
            (35, "Flow step 7"),
            (65, "Flow step 13"),
        ])
    );
    assert_eq!(
        shown(
            false,
            vec![(0, flow(1)), (5, flow(2)), (6, flow(3)), (7, solved())]
        ),
        expected(&[(0, "Flow step 1"), (7, "Flow step 3")])
    );
}

#[test]
fn a_held_line_is_shown_when_due_and_heartbeats_add_none() {
    let events = vec![
        (0, flow(1)),
        (20, flow(2)),
        (22, heartbeat_of(flow(2))),
        (30, heartbeat_of(flow(2))),
        (62, heartbeat_of(flow(2))),
        (70, linear_solve_in(2)),
    ];
    assert_eq!(
        shown(false, events),
        expected(&[(0, "Flow step 1"), (30, "Flow step 2")])
    );
}

#[test]
fn another_logged_event_is_no_flow_step() {
    let mut other = flow(2);
    other.operation = "fluid_flow_second_method".into();
    assert_eq!(
        shown(false, vec![(0, flow(1)), (40, other), (41, solved())]),
        expected(&[(0, "Flow step 1")])
    );
}

#[test]
fn each_repeated_flow_solve_shows_its_last_line() {
    let events = vec![
        (0, flow(1)),
        (2, flow(2)),
        (4, flow(1)),
        (6, flow(2)),
        (7, flow(3)),
        (8, solved()),
    ];
    assert_eq!(
        shown(false, events),
        expected(&[(0, "Flow step 1"), (4, "Flow step 2"), (8, "Flow step 3")])
    );
}

#[test]
fn a_study_over_time_shows_time_steps_and_flow_steps_only_between_them() {
    let operation = "fea.run_fluid_transient";
    let mut quick = Vec::new();
    for step in 1..=8 {
        quick.push((step * 10 - 5, flow(1)));
        quick.push((step * 10 - 2, flow(2)));
        quick.push((step * 10, counted(operation, step, 8)));
    }
    quick.push((81, solved()));
    assert_eq!(
        shown(true, quick),
        expected(&[
            (5, "Flow step 1"),
            (35, "Time step 3 of 8"),
            (65, "Time step 6 of 8"),
            (81, "Time step 8 of 8"),
        ])
    );
    let slow = vec![
        (0, counted(operation, 1, 8)),
        (40, flow(1)),
        (50, flow(2)),
        (75, flow(3)),
    ];
    assert_eq!(
        shown(true, slow),
        expected(&[
            (0, "Time step 1 of 8"),
            (40, "Flow step 1"),
            (75, "Flow step 3"),
        ])
    );
}

#[test]
fn time_steps_are_counted_alike_whatever_the_physics() {
    let mut acoustic = advanced();
    acoustic.solver = Some(runmat_analysis_fea::FeaSolverProgress {
        method: "cg".into(),
        preconditioner: "none".into(),
        equations: 10,
        iteration: 3,
        relative_residual: None,
        target_relative_residual: None,
        reduction_per_hundred_iterations: None,
        step: Some(4),
        steps: Some(9),
        elapsed_ms: 1,
    });
    for event in [
        acoustic,
        counted("fea.run_fluid_structure_transient", 4, 9),
        counted("fea.run_thermal", 4, 10),
    ] {
        assert_eq!(
            shown(true, vec![(0, event.clone())]),
            expected(&[(0, "Time step 4 of 9")])
        );
        assert!(shown(false, vec![(0, event)]).is_empty());
    }
}
