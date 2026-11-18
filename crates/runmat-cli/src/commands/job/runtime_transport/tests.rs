use super::*;

#[test]
fn scheduler_states_are_parsed_from_the_canonical_run_contract() {
    for (wire, expected) in [
        ("pending_admission", ExecutionHandleState::Queued),
        ("queued", ExecutionHandleState::Queued),
        ("starting_driver", ExecutionHandleState::Queued),
        ("running", ExecutionHandleState::Running),
        ("cancelling", ExecutionHandleState::Running),
        ("succeeded", ExecutionHandleState::Finished),
        ("failed", ExecutionHandleState::Failed),
        ("indeterminate", ExecutionHandleState::Failed),
        ("cancelled", ExecutionHandleState::Cancelled),
    ] {
        assert_eq!(state(wire).unwrap(), expected);
    }
    assert!(state("invented-success").is_err());
}

#[test]
fn one_selected_revision_cannot_be_rebound_to_different_policy_bytes() {
    let jobs = CliRemoteJobs::default();
    let revision = ProgramRevision::new(
        runmat_execution::Digest::sha256(b"policy-test-graph"),
        runmat_execution::Digest::sha256(b"policy-test-source"),
        runmat_core::program_environment(runmat_core::CompatMode::Matlab),
    )
    .unwrap();
    let mut policy = runmat_config::runtime::ClusterRuntimePolicy::built_in();
    let object = runmat_core::cluster_settings::capture_project_policy(&policy).unwrap();
    let encoded: Arc<[u8]> = Arc::from(serde_json::to_vec(&object).unwrap());
    jobs.install_project_policy(revision.clone(), encoded.clone())
        .unwrap();
    jobs.install_project_policy(revision.clone(), encoded)
        .unwrap();
    policy.jit.threshold += 1;
    let changed = runmat_core::cluster_settings::capture_project_policy(&policy).unwrap();
    let error = jobs
        .install_project_policy(revision, Arc::from(serde_json::to_vec(&changed).unwrap()))
        .unwrap_err();
    assert!(error.to_string().contains("cannot be rebound"));
}

#[test]
fn remote_selection_and_lifecycle_reject_invalid_local_authority_before_network_io() {
    let jobs = CliRemoteJobs::default();
    let runtime = RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ));
    assert!(jobs.resolve_cluster("", &runtime).is_err());
    assert!(matches!(
        jobs.cancel("unissued-run", &runtime),
        Err(ExecutionServiceError::UnknownHandle)
    ));
    assert!(matches!(
        jobs.inspect("unissued-run", &runtime),
        Err(ExecutionServiceError::UnknownHandle)
    ));
    assert!(matches!(
        jobs.outputs("unissued-run", &runtime),
        Err(ExecutionServiceError::UnknownHandle)
    ));
}
