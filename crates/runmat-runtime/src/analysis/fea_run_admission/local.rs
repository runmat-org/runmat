//! Local FEA admission: meshing and solving on this machine run offline.
//!
//! Local simulation is unmetered (nallana, 2026-12-11). A local root gets an unlimited operation
//! budget from this host without sign-in, an organization or a RunMat Server round trip. The usage
//! ledger still counts operations so a host can show the work a run did; nothing refuses work on
//! that count. Cluster runs install their own server-leased host and never reach this one.
use super::{
    FeaRunAdmission, FeaRunBudget, FeaRunDenied, FeaRunOutcome, FeaRunPermit, FeaRunRequest,
    FeaRunSite, FeaRunUsage,
};
use runmat_simulation_usage::OperationCount;

/// How often a local run's liveness monitor wakes. The local permit renews nothing, so this only
/// bounds how long a finished run's monitor thread sleeps before it notices the run ended.
pub const LOCAL_FEA_HEARTBEAT_MILLIS: u64 = 120_000;

/// The budget every local run receives: the whole operation range, already granted, with an
/// expiry far beyond any run. `FeaRunBudget::validate` accepts it.
pub fn local_fea_run_budget() -> FeaRunBudget {
    FeaRunBudget {
        budget_ops: OperationCount::from_operations(u64::MAX),
        granted_ops: OperationCount::from_operations(u64::MAX),
        // 9999-12-31T23:59:59Z: representable in JavaScript dates and in every host's clock.
        expires_at_unix_millis: 253_402_300_799_000,
        heartbeat_millis: LOCAL_FEA_HEARTBEAT_MILLIS,
    }
}

/// The admission host for local runs. Hosts need not install it: when no host is installed, the
/// runtime admits local roots through this type.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalFeaRunAdmission;

impl FeaRunAdmission for LocalFeaRunAdmission {
    fn admit(&self, request: &FeaRunRequest) -> Result<Box<dyn FeaRunPermit>, FeaRunDenied> {
        request.validate()?;
        // A dispatched (cluster) root must run under the cluster's leased host.
        if request.site != FeaRunSite::Local {
            return Err(FeaRunDenied::LicenseInvalid);
        }
        Ok(Box::new(LocalFeaRunPermit))
    }
}

struct LocalFeaRunPermit;

impl FeaRunPermit for LocalFeaRunPermit {
    fn budget(&self) -> FeaRunBudget {
        local_fea_run_budget()
    }
    fn heartbeat(&self, _: &FeaRunUsage) -> Result<FeaRunBudget, FeaRunDenied> {
        Ok(local_fea_run_budget())
    }
    fn request_grant(
        &self,
        _: &FeaRunUsage,
        _: OperationCount,
    ) -> Result<FeaRunBudget, FeaRunDenied> {
        Ok(local_fea_run_budget())
    }
    fn settle(self: Box<Self>, _: FeaRunOutcome, _: &FeaRunUsage) -> Result<(), FeaRunDenied> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
}
