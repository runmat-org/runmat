use super::*;
use crate::analysis::fea_run_admission::{FeaRunKind, FeaRunScope};

fn request() -> FeaRunRequest {
    FeaRunRequest::local(
        FeaRunKind::Solve,
        1_000,
        runmat_execution::Digest::sha256(b"local offline study"),
    )
    .unwrap()
}

#[test]
fn local_budget_is_valid_and_unlimited() {
    let budget = local_fea_run_budget();
    budget.validate().unwrap();
    assert_eq!(budget.granted_ops, budget.budget_ops);
    assert_eq!(budget.budget_ops.operations(), u64::MAX);
}

#[test]
fn local_admission_grants_local_roots_and_refuses_dispatched_ones() {
    let permit = LocalFeaRunAdmission.admit(&request()).unwrap();
    assert_eq!(permit.budget(), local_fea_run_budget());
    let mut dispatched = request();
    dispatched.site = FeaRunSite::Dispatched;
    assert_eq!(
        LocalFeaRunAdmission.admit(&dispatched).err(),
        Some(FeaRunDenied::LicenseInvalid)
    );
}

#[test]
fn a_local_root_runs_with_no_installed_host() {
    // No host, no sign-in, no server: the root is admitted, does its work and settles.
    let _host_state = crate::analysis::tests::analysis_test_guard();
    let _none = super::super::replace_fea_run_admission(None).unwrap();
    let scope = FeaRunScope::admit(request()).unwrap();
    let value = scope.run_checked_sync(|| 42).unwrap();
    assert_eq!(value, 42);
    scope.settle(FeaRunOutcome::Completed).unwrap();
}
