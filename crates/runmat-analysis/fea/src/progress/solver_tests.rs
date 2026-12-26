use super::*;
use std::sync::{Arc, Mutex};

fn report(phase: ProgressPhase, iteration: usize, residual: f64) {
    report_solver_progress(Progress::new(phase, iteration, residual, 0));
}

#[test]
fn krylov_iterations_and_factorization_reach_the_installed_handler() {
    let events = Arc::new(Mutex::new(Vec::<FeaProgressEvent>::new()));
    let sink = Arc::clone(&events);
    let _context = super::super::replace_fea_progress_context(super::super::FeaProgressContext {
        handler: Some(Arc::new(move |event| sink.lock().unwrap().push(event))),
        ..Default::default()
    });
    report(ProgressPhase::NumericFactorization, 0, 0.0);
    report(ProgressPhase::FactorizationComplete, 0, 0.0);
    // Within the event interval of the factorization events.
    report(ProgressPhase::Krylov, 16, 1.0e-3);
    std::thread::sleep(MINIMUM_EVENT_INTERVAL);
    report(ProgressPhase::Krylov, 32, 2.5e-6);
    // A finish without a reported start is not sent.
    report(ProgressPhase::FactorizationComplete, 0, 0.0);

    let events = events.lock().unwrap();
    assert_eq!(events.len(), 3, "{events:?}");
    assert!(events
        .iter()
        .all(|event| event.phase == FeaProgressPhase::Solve
            && event.status == FeaProgressStatus::Advanced));
    assert_eq!(events[0].metadata[UNIT_METADATA], "factorization");
    assert_eq!((events[0].current, events[0].total), (Some(0), Some(1)));
    assert_eq!((events[1].current, events[1].total), (Some(1), Some(1)));
    assert!(events[1].metadata.contains_key("factorizationMs"));
    assert_eq!(events[2].current, Some(32));
    assert_eq!(events[2].metadata["iteration"], "32");
    assert_eq!(events[2].metadata["residual"], "2.5e-6");
    assert_eq!(events[2].message, "Iteration 32, relative residual 2.50e-6");
}

#[test]
fn an_open_solve_scope_adds_the_structured_solver_state() {
    let events = Arc::new(Mutex::new(Vec::<FeaProgressEvent>::new()));
    let sink = Arc::clone(&events);
    let _context = super::super::replace_fea_progress_context(super::super::FeaProgressContext {
        handler: Some(Arc::new(move |event| sink.lock().unwrap().push(event))),
        ..Default::default()
    });
    std::thread::sleep(MINIMUM_EVENT_INTERVAL);
    {
        let _step = StepScope::open(1, 3);
        let _solve = SolveScope::open("pcg", "amg", 61_542);
        report_solver_progress(Progress {
            target: 1.0e-8,
            reduction_per_100: 0.5,
            ..Progress::new(ProgressPhase::Krylov, 400, 3.0e-5, 0)
        });
    }
    std::thread::sleep(MINIMUM_EVENT_INTERVAL);
    // Outside the scope the event has no solver state.
    report(ProgressPhase::Krylov, 416, 2.0e-5);

    let events = events.lock().unwrap();
    assert_eq!(events.len(), 2, "{events:?}");
    let solver = events[0].solver.as_ref().expect("solver state");
    assert_eq!(solver.method, "pcg");
    assert_eq!(solver.preconditioner, "amg");
    assert_eq!(solver.equations, 61_542);
    assert_eq!(solver.iteration, 400);
    assert_eq!(solver.relative_residual, Some(3.0e-5));
    assert_eq!(solver.target_relative_residual, Some(1.0e-8));
    assert_eq!(solver.reduction_per_hundred_iterations, Some(0.5));
    assert_eq!((solver.step, solver.steps), (Some(1), Some(3)));
    assert_eq!(
        events[0].message,
        "Iteration 400, relative residual 3.00e-5 (target 1.00e-8), 0.500 reduction per 100 iterations"
    );
    let json = serde_json::to_value(&events[0]).unwrap();
    for key in [
        "method",
        "preconditioner",
        "equations",
        "iteration",
        "relativeResidual",
        "targetRelativeResidual",
        "reductionPerHundredIterations",
        "step",
        "steps",
        "elapsedMs",
    ] {
        assert!(json["solver"].get(key).is_some(), "{key} missing: {json}");
    }
    assert!(events[1].solver.is_none());
}

#[test]
fn a_direct_solve_says_what_it_is_doing_before_its_factorization_ends() {
    let events = Arc::new(Mutex::new(Vec::<FeaProgressEvent>::new()));
    let sink = Arc::clone(&events);
    let _context = super::super::replace_fea_progress_context(super::super::FeaProgressContext {
        handler: Some(Arc::new(move |event| sink.lock().unwrap().push(event))),
        ..Default::default()
    });
    std::thread::sleep(MINIMUM_EVENT_INTERVAL);
    {
        let _solve = SolveScope::open("sparse_cholesky", "none", 1_061_542);
        report(ProgressPhase::Ordering, 0, 0.0);
        report(ProgressPhase::SymbolicFactorization, 0, 0.0);
        report(ProgressPhase::NumericFactorization, 0, 0.0);
    }
    std::thread::sleep(MINIMUM_EVENT_INTERVAL);
    report(ProgressPhase::Ordering, 0, 0.0);

    let events = events.lock().unwrap();
    let messages: Vec<&str> = events.iter().map(|event| event.message.as_str()).collect();
    assert_eq!(
        messages,
        [
            "Ordering 1,061,542 equations",
            "Factorizing 1,061,542 equations",
            "Ordering the system matrix"
        ]
    );
    let solver = events[0].solver.as_ref().expect("solver state");
    assert_eq!(solver.method, "sparse_cholesky");
    // An ordering has no count to show.
    assert_eq!((events[0].current, events[0].total), (None, None));
}

#[test]
fn linear_solves_inside_a_step_repeat_its_line() {
    let events = Arc::new(Mutex::new(Vec::<FeaProgressEvent>::new()));
    let sink = Arc::clone(&events);
    let _context = super::super::replace_fea_progress_context(super::super::FeaProgressContext {
        handler: Some(Arc::new(move |event| sink.lock().unwrap().push(event))),
        ..Default::default()
    });
    let next = |phase, iteration| {
        std::thread::sleep(MINIMUM_EVENT_INTERVAL);
        report(phase, iteration, 2.5e-6);
    };
    {
        let line = LineScope::open("Flow step 1");
        next(ProgressPhase::NumericFactorization, 0);
        next(ProgressPhase::Krylov, 16);
        line.set("Flow step 1: remaining error 2.0e-2, target 1e-8");
        next(ProgressPhase::Krylov, 32);
    }
    next(ProgressPhase::Krylov, 48);

    let events = events.lock().unwrap();
    let shown = events
        .iter()
        .map(|event| {
            (
                event.message.as_str(),
                event.metadata.get(DETAIL_METADATA).map(String::as_str),
            )
        })
        .collect::<Vec<_>>();
    let finished = "Flow step 1: remaining error 2.0e-2, target 1e-8";
    assert_eq!(
        shown,
        [
            ("Flow step 1", Some("Factorizing the system matrix")),
            (
                "Flow step 1",
                Some("Iteration 16, relative residual 2.50e-6")
            ),
            (finished, Some("Iteration 32, relative residual 2.50e-6")),
            ("Iteration 48, relative residual 2.50e-6", None),
        ]
    );
    assert!(events.iter().all(|event| event.total.is_none()));
    assert_eq!(events[2].metadata["iteration"], "32");
}
