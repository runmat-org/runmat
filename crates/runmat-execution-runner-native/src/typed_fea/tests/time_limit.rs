use super::*;

fn options(limit: Option<RunTimeLimit>) -> LocalFeaExecutionOptions {
    LocalFeaExecutionOptions {
        time_limit: limit,
        ..Default::default()
    }
}

fn block_on(
    future: impl std::future::Future<Output = Result<LocalFeaExecution, FeaExecutionError>>,
) -> Result<LocalFeaExecution, FeaExecutionError> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

/// A phase that computes on its thread until it sees the interrupt, or fails after `most`.
fn compute(most: Duration) -> Result<LocalFeaExecution, FeaExecutionError> {
    let started = Instant::now();
    while started.elapsed() < most {
        if runmat_runtime::interrupt::is_cancelled() {
            return Err("cancelled".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    Err("nothing stopped the phase".into())
}

#[test]
fn a_run_stops_at_its_limit_and_names_the_phase() {
    let limit = RunTimeLimit::starting_now(Some(Duration::from_millis(300)));
    let error = block_on(supervise(options(Some(limit)), |options| async move {
        options.progress_observer.unwrap()(FeaProgressEvent {
            operation: "test".into(),
            phase: FeaProgressPhase::Solve,
            status: FeaProgressStatus::Started,
            message: "solve".into(),
            current: None,
            total: None,
            fraction: None,
            metadata: Default::default(),
            solver: None,
        });
        compute(Duration::from_secs(20))
    }))
    .unwrap_err();
    let FeaExecutionError::TimeLimit(reached) = &error else {
        panic!("{error}");
    };
    assert_eq!(reached.limit, Duration::from_millis(300));
    assert_eq!(reached.phase, FeaProgressPhase::Solve);
    assert!(error
        .to_string()
        .starts_with("The run reached its time limit of 300 ms while solving, which had taken"));
}

#[test]
fn a_limit_raised_during_the_run_lets_it_go_on() {
    let limit = RunTimeLimit::starting_now(Some(Duration::from_millis(200)));
    let host = limit.clone();
    let error = block_on(supervise(options(Some(limit)), |_| async move {
        host.set(None);
        compute(Duration::from_millis(600))
    }))
    .unwrap_err();
    assert_eq!(error.to_string(), "nothing stopped the phase");
}

#[test]
fn a_run_without_a_limit_keeps_its_own_result() {
    for limit in [None, Some(RunTimeLimit::starting_now(None))] {
        let error = block_on(supervise(options(limit), |_| async {
            compute(Duration::from_millis(50))
        }))
        .unwrap_err();
        assert_eq!(error.to_string(), "nothing stopped the phase");
    }
}

#[test]
fn a_question_ends_at_the_limit_of_its_run() {
    let limit = RunTimeLimit::starting_now(Some(Duration::from_millis(300)));
    let asked = futures::executor::block_on(limit.during(|| compute(Duration::from_secs(20))));
    assert!(matches!(asked, Err(FeaExecutionError::TimeLimit(_))));
}

#[test]
fn a_run_repeated_after_its_question_keeps_the_limit() {
    let limit = RunTimeLimit::starting_now(Some(Duration::from_millis(500)));
    let run = |most| {
        block_on(supervise(
            options(Some(limit.clone())),
            move |_| async move { compute(most) },
        ))
        .unwrap_err()
    };
    assert_eq!(
        run(Duration::from_millis(20)).to_string(),
        "nothing stopped the phase"
    );
    assert!(futures::executor::block_on(limit.during(|| true)).unwrap());
    assert!(matches!(
        run(Duration::from_secs(20)),
        FeaExecutionError::TimeLimit(_)
    ));
}
